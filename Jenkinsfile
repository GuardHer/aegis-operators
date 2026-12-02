pipeline {
    agent any

    options {
        buildDiscarder(logRotator(numToKeepStr: '30', artifactNumToKeepStr: '15'))
        timestamps()
        timeout(time: 20, unit: 'MINUTES')
        disableConcurrentBuilds()
    }

    triggers {
        pollSCM('H/5 * * * *')
    }

    parameters {
        string(
            name: 'TARGET_OPERATORS',
            defaultValue: 'AUTO',
            description: 'AUTO=自动检测本次变更的算子(首次构建则全量), ALL=全部算子, 或逗号分隔如 helmet_cls,person_det'
        )
        choice(
            name: 'ARCHIVE_FORMAT',
            choices: ['zip', 'tar.gz'],
            description: '算子归档包格式'
        )
        booleanParam(
            name: 'REFRESH_VENV',
            defaultValue: false,
            description: '强制更新缓存的 Python 虚拟环境与 aegis-runtime SDK'
        )
        booleanParam(
            name: 'INSTALL_HEAVY_ML_DEPS',
            defaultValue: false,
            description: '是否安装 ultralytics / onnxruntime / opencv 等重型依赖'
        )
    }

    environment {
        REPO_URL     = 'https://github.com/GuardHer/aegis-operators.git'
        REPO_BRANCH  = 'master'
        PYTHON_IMAGE = 'python:3.11-slim'
    }

    stages {
        stage('Checkout') {
            steps {
                git branch: "${env.REPO_BRANCH}",
                    credentialsId: 'github-token',
                    url: "${env.REPO_URL}"
                sh '''#!/usr/bin/env bash
set -euo pipefail
echo "=== Tooling Check ==="
git --version
git lfs version
git lfs pull
docker --version
'''
            }
        }

        stage('Detect Changed Operators') {
            steps {
                script {
                    def targets = sh(
                        script: '''#!/usr/bin/env bash
set -euo pipefail
REQ="${TARGET_OPERATORS:-AUTO}"
ALL_OPS=$(find operators -mindepth 2 -maxdepth 2 -name operator.yaml | awk -F/ '{print $2}' | sort)

if [ "$REQ" = "ALL" ]; then
    echo "$ALL_OPS" | xargs
    exit 0
fi

if [ "$REQ" != "AUTO" ]; then
    echo "$REQ" | tr ',' ' ' | xargs
    exit 0
fi

PREV="${GIT_PREVIOUS_SUCCESSFUL_COMMIT:-}"
if [ -z "$PREV" ] || ! git cat-file -e "${PREV}^{commit}" 2>/dev/null; then
    echo "$ALL_OPS" | xargs
    exit 0
fi

CHANGED_FILES=$(git diff --name-only "$PREV" HEAD || true)
if echo "$CHANGED_FILES" | grep -Eq '^(scripts/|requirements-dev[.]txt|Jenkinsfile)'; then
    echo "$ALL_OPS" | xargs
    exit 0
fi

CHANGED_OPS=$(echo "$CHANGED_FILES" | awk -F/ '$1=="operators" && NF>=3 {print $2}' | sort -u)
EXISTING=""
for op in $CHANGED_OPS; do
    if [ -f "operators/${op}/operator.yaml" ]; then
        EXISTING="${EXISTING} ${op}"
    fi
done
echo "$EXISTING" | xargs || true
''',
                        returnStdout: true
                    ).trim()

                    env.RESOLVED_OPERATORS = targets
                    echo "Resolved target operators: '${env.RESOLVED_OPERATORS}'"
                    if (!targets) {
                        currentBuild.description = 'No operator changes detected (skipped)'
                    } else {
                        currentBuild.description = "Operators: ${targets}"
                    }
                }
            }
        }

        stage('Prepare Python Env') {
            when {
                expression { env.RESOLVED_OPERATORS?.trim() }
            }
            steps {
                withCredentials([usernamePassword(
                    credentialsId: 'github-token',
                    usernameVariable: 'GH_USER',
                    passwordVariable: 'GH_PASS'
                )]) {
                    sh '''#!/usr/bin/env bash
set -euo pipefail
CACHE_DIR="${JENKINS_HOME:-/var/jenkins_home}/cache"
SDK_DIR="${CACHE_DIR}/aegis-vision-sdk"
VENV_DIR="${CACHE_DIR}/aegis-operators-venv"
mkdir -p "${CACHE_DIR}"

if [ "${REFRESH_VENV:-false}" = "true" ] || [ ! -d "${SDK_DIR}/runtime/unified-runtime" ]; then
    rm -rf "${SDK_DIR}"
    AUTH_B64=$(printf 'x-access-token:%s' "${GH_PASS}" | base64 -w0)
    git -c "http.extraheader=AUTHORIZATION: basic ${AUTH_B64}" clone --depth 1 --filter=blob:none --sparse https://github.com/GuardHer/AegisVision.git "${SDK_DIR}"
    git -C "${SDK_DIR}" -c "http.extraheader=AUTHORIZATION: basic ${AUTH_B64}" sparse-checkout set runtime/unified-runtime
fi

docker run --rm -i --volumes-from "$(hostname)" -u "$(id -u):$(id -g)" -e HOME=/tmp -e PIP_CACHE_DIR="${CACHE_DIR}/pip" -e VENV_DIR="${VENV_DIR}" -e SDK_DIR="${SDK_DIR}" -e REFRESH_VENV="${REFRESH_VENV:-false}" -e INSTALL_HEAVY_ML_DEPS="${INSTALL_HEAVY_ML_DEPS:-false}" -w "${WORKSPACE}" "${PYTHON_IMAGE}" bash -s <<'EOF'
set -euo pipefail
if [ "${REFRESH_VENV}" = "true" ] || [ ! -x "${VENV_DIR}/bin/aegis-op" ]; then
    if [ ! -x "${VENV_DIR}/bin/python" ]; then
        python3 -m venv "${VENV_DIR}"
    fi
    "${VENV_DIR}/bin/pip" install --upgrade pip wheel
    "${VENV_DIR}/bin/pip" install --upgrade pyyaml pytest pydantic
    "${VENV_DIR}/bin/pip" install --upgrade "${SDK_DIR}/runtime/unified-runtime"
fi
if [ "${INSTALL_HEAVY_ML_DEPS}" = "true" ]; then
    "${VENV_DIR}/bin/pip" install -r requirements-dev.txt
fi
"${VENV_DIR}/bin/aegis-op" --help >/dev/null
echo "Python environment ready: ${VENV_DIR}"
EOF
'''
                }
            }
        }

        stage('Validate & Contract Check') {
            when {
                expression { env.RESOLVED_OPERATORS?.trim() }
            }
            steps {
                sh '''#!/usr/bin/env bash
set -euo pipefail
VENV_DIR="${JENKINS_HOME:-/var/jenkins_home}/cache/aegis-operators-venv"
docker run --rm -i --volumes-from "$(hostname)" -u "$(id -u):$(id -g)" -e HOME=/tmp -e VENV_DIR="${VENV_DIR}" -e RESOLVED_OPERATORS="${RESOLVED_OPERATORS}" -w "${WORKSPACE}" "${PYTHON_IMAGE}" bash -s <<'EOF'
set -euo pipefail
for op in ${RESOLVED_OPERATORS}; do
    echo ">>> Validating operators/${op}"
    "${VENV_DIR}/bin/aegis-op" validate "operators/${op}"
done
EOF
'''
            }
        }

        stage('Test & Smoke Run') {
            when {
                expression { env.RESOLVED_OPERATORS?.trim() }
            }
            steps {
                sh '''#!/usr/bin/env bash
set -euo pipefail
VENV_DIR="${JENKINS_HOME:-/var/jenkins_home}/cache/aegis-operators-venv"
docker run --rm -i --volumes-from "$(hostname)" -u "$(id -u):$(id -g)" -e HOME=/tmp -e VENV_DIR="${VENV_DIR}" -e RESOLVED_OPERATORS="${RESOLVED_OPERATORS}" -w "${WORKSPACE}" "${PYTHON_IMAGE}" bash -s <<'EOF'
set -euo pipefail
if [ -d tests ]; then
    "${VENV_DIR}/bin/pytest" tests -v
fi
for op in ${RESOLVED_OPERATORS}; do
    echo ">>> Mock smoke test: operators/${op}"
    "${VENV_DIR}/bin/aegis-op" run "operators/${op}" --mock
done
EOF
'''
            }
        }

        stage('Pack & Archive') {
            when {
                expression { env.RESOLVED_OPERATORS?.trim() }
            }
            steps {
                sh '''#!/usr/bin/env bash
set -euo pipefail
VENV_DIR="${JENKINS_HOME:-/var/jenkins_home}/cache/aegis-operators-venv"
rm -rf dist
mkdir -p dist
docker run --rm -i --volumes-from "$(hostname)" -u "$(id -u):$(id -g)" -e HOME=/tmp -e VENV_DIR="${VENV_DIR}" -e RESOLVED_OPERATORS="${RESOLVED_OPERATORS}" -e ARCHIVE_FORMAT="${ARCHIVE_FORMAT:-zip}" -w "${WORKSPACE}" "${PYTHON_IMAGE}" bash -s <<'EOF'
set -euo pipefail
"${VENV_DIR}/bin/python" scripts/pack.py --format "${ARCHIVE_FORMAT}" --out-dir dist ${RESOLVED_OPERATORS}
EOF
(cd dist && sha256sum * > SHA256SUMS.txt)
cat dist/SHA256SUMS.txt
'''
                archiveArtifacts artifacts: 'dist/*', fingerprint: true, allowEmptyArchive: false
            }
        }
    }

    post {
        failure {
            echo "aegis-operators-pipeline FAILED for operators: ${env.RESOLVED_OPERATORS ?: 'N/A'}"
        }
        success {
            echo "aegis-operators-pipeline SUCCEEDED for operators: ${env.RESOLVED_OPERATORS ?: 'none (no changes)'}"
        }
    }
}
