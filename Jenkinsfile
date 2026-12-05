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
            description: 'AUTO=自动检测本次变更的算子(首次构建则全量), ALL=全部算子, 或逗号分隔如 helmet_cls,person_det 或 task/helmet_cls'
        )
        choice(
            name: 'ARCHIVE_FORMAT',
            choices: ['zip', 'tar.gz'],
            description: '算子归档包格式'
        )
        string(
            name: 'SDK_REPO_URL',
            defaultValue: '',
            description: 'AegisVision 主仓库地址（留空则自动按同组兄弟仓库推导，将当前仓库 URL 中的 aegis-operators 替换为 AegisVision）'
        )
        string(
            name: 'GIT_CREDENTIALS_ID',
            defaultValue: '',
            description: 'Jenkins 中拉取 HTTPS Git 仓库所用的凭据 ID（SSH 拉取或免密内网仓库可留空）'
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
        string(
            name: 'PIP_INDEX_URL',
            defaultValue: 'https://pypi.tuna.tsinghua.edu.cn/simple',
            description: 'Python PyPI 镜像源地址'
        )
        string(
            name: 'DOCKER_REGISTRY_MIRROR',
            defaultValue: 'docker.1ms.run',
            description: 'Docker 镜像加速前缀（仅本地无缓存时使用，失败自动回退默认源；留空则走宿主机 daemon.json）'
        )
        booleanParam(
            name: 'PACK_BUNDLE',
            defaultValue: true,
            description: '打包 ≥ 2 个算子时，额外生成一个一键批量导入合包（aegis-operators-bundle-b<构建号>.zip）'
        )
        choice(
            name: 'COMPILE_MODE',
            choices: ['so', 'source'],
            description: '算子编译模式：so=Cython 编译为原生 .so（默认，不含 .py 源码）；source=明文 .py 源码'
        )
    }

    environment {
        PYTHON_IMAGE = 'python:3.11-slim'
        BUILDER_IMAGE = 'aegis-operators-builder:py311'
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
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
ALL_DIRS=$(find operators -mindepth 2 -maxdepth 4 -name operator.yaml -exec dirname {} ';' | sed 's|^operators/||' | sort)

if [ "$REQ" = "ALL" ]; then
    echo "$ALL_DIRS" | xargs
    exit 0
fi

if [ "$REQ" != "AUTO" ]; then
    MATCHED=""
    for raw in $(echo "$REQ" | tr ',' ' '); do
        clean="${raw#operators/}"
        if [ -f "operators/${clean}/operator.yaml" ]; then
            MATCHED="${MATCHED} ${clean}"
        else
            found=$(echo "$ALL_DIRS" | awk -F/ -v k="$clean" '$NF==k {print $0; exit}')
            if [ -n "$found" ]; then
                MATCHED="${MATCHED} ${found}"
            else
                echo "ERROR: operator not found: ${raw}" >&2
                exit 1
            fi
        fi
    done
    echo "$MATCHED" | xargs
    exit 0
fi

PREV="${GIT_PREVIOUS_SUCCESSFUL_COMMIT:-}"
if [ -z "$PREV" ] || ! git cat-file -e "${PREV}^{commit}" 2>/dev/null; then
    echo "$ALL_DIRS" | xargs
    exit 0
fi

CHANGED_FILES=$(git diff --name-only "$PREV" HEAD || true)
if echo "$CHANGED_FILES" | grep -Eq '^(scripts/|requirements-dev[.]txt|pyproject[.]toml|Jenkinsfile)'; then
    echo "$ALL_DIRS" | xargs
    exit 0
fi

MATCHED=""
for rel in $ALL_DIRS; do
    if echo "$CHANGED_FILES" | grep -Fq "operators/${rel}/"; then
        MATCHED="${MATCHED} ${rel}"
    fi
done
echo "$MATCHED" | xargs || true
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
                script {
                    def runPrep = {
                        sh '''#!/usr/bin/env bash
set -euo pipefail
CACHE_DIR="${JENKINS_HOME:-/var/jenkins_home}/cache"
SDK_DIR="${CACHE_DIR}/aegis-vision-sdk"
VENV_DIR="${CACHE_DIR}/aegis-operators-venv"
mkdir -p "${CACHE_DIR}"

RESOLVED_SDK_URL="${SDK_REPO_URL:-}"
if [ -z "${RESOLVED_SDK_URL}" ]; then
    ORIGIN_URL=$(git remote get-url origin)
    RESOLVED_SDK_URL=$(echo "${ORIGIN_URL}" | sed 's|aegis-operators|AegisVision|g')
fi

if [ "${REFRESH_VENV:-false}" = "true" ] || [ ! -d "${SDK_DIR}/runtime/unified-runtime" ]; then
    rm -rf "${SDK_DIR}"
    if [ -n "${GIT_USER:-}" ] && [ -n "${GIT_PASS:-}" ] && [[ "${RESOLVED_SDK_URL}" == http* ]]; then
        AUTH_B64=$(printf '%s:%s' "${GIT_USER}" "${GIT_PASS}" | base64 -w0)
        git -c "http.extraheader=AUTHORIZATION: basic ${AUTH_B64}" clone --depth 1 --filter=blob:none --sparse "${RESOLVED_SDK_URL}" "${SDK_DIR}"
        git -C "${SDK_DIR}" -c "http.extraheader=AUTHORIZATION: basic ${AUTH_B64}" sparse-checkout set runtime/unified-runtime
    else
        git clone --depth 1 --filter=blob:none --sparse "${RESOLVED_SDK_URL}" "${SDK_DIR}"
        git -C "${SDK_DIR}" sparse-checkout set runtime/unified-runtime
    fi
fi

MIRROR="${DOCKER_REGISTRY_MIRROR:-}"
if [ -n "${MIRROR}" ] && [ "${MIRROR%/}" = "${MIRROR}" ]; then MIRROR="${MIRROR}/"; fi
if ! docker image inspect "${PYTHON_IMAGE}" >/dev/null 2>&1 && [ -n "${MIRROR}" ]; then
    if docker pull "${MIRROR}${PYTHON_IMAGE}"; then docker tag "${MIRROR}${PYTHON_IMAGE}" "${PYTHON_IMAGE}"; fi
fi
PULL_FLAG=""
if docker image inspect "${PYTHON_IMAGE}" >/dev/null 2>&1; then PULL_FLAG="--pull=never"; fi

if [ "${COMPILE_MODE:-so}" = "so" ] && ! docker image inspect "${BUILDER_IMAGE}" >/dev/null 2>&1; then
    echo ">>> Building cached Cython builder image ${BUILDER_IMAGE} (one-time)..."
    docker build -t "${BUILDER_IMAGE}" - <<DOCKERFILE
FROM ${PYTHON_IMAGE}
RUN sed -i -E 's|deb[.]debian[.]org|mirrors.tuna.tsinghua.edu.cn|g; s|security[.]debian[.]org|mirrors.tuna.tsinghua.edu.cn|g' /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources 2>/dev/null || true
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
DOCKERFILE
fi

NEED_SDK_REFRESH="${REFRESH_VENV:-false}"
if [ "${NEED_SDK_REFRESH}" != "true" ] && [ -x "${VENV_DIR}/bin/python" ]; then
    if ! docker run --rm -i ${PULL_FLAG} --volumes-from "$(hostname)" -u "$(id -u):$(id -g)" -e HOME=/tmp -e VENV_DIR="${VENV_DIR}" "${PYTHON_IMAGE}" "${VENV_DIR}/bin/python" -c "import inspect, Cython, setuptools; from aegis_runtime.contract.manifest import pack_operator; assert 'compile_so' in inspect.signature(pack_operator).parameters" >/dev/null 2>&1; then
        echo ">>> Cached SDK or Cython toolchain outdated; auto-refreshing..."
        NEED_SDK_REFRESH="true"
        rm -rf "${SDK_DIR}"
        if [ -n "${GIT_USER:-}" ] && [ -n "${GIT_PASS:-}" ] && [[ "${RESOLVED_SDK_URL}" == http* ]]; then
            AUTH_B64=$(printf '%s:%s' "${GIT_USER}" "${GIT_PASS}" | base64 -w0)
            git -c "http.extraheader=AUTHORIZATION: basic ${AUTH_B64}" clone --depth 1 --filter=blob:none --sparse "${RESOLVED_SDK_URL}" "${SDK_DIR}"
            git -C "${SDK_DIR}" -c "http.extraheader=AUTHORIZATION: basic ${AUTH_B64}" sparse-checkout set runtime/unified-runtime
        else
            git clone --depth 1 --filter=blob:none --sparse "${RESOLVED_SDK_URL}" "${SDK_DIR}"
            git -C "${SDK_DIR}" sparse-checkout set runtime/unified-runtime
        fi
    fi
fi

docker run --rm -i ${PULL_FLAG} --volumes-from "$(hostname)" -u "$(id -u):$(id -g)" -e HOME=/tmp -e PIP_INDEX_URL="${PIP_INDEX_URL}" -e PIP_CACHE_DIR="${CACHE_DIR}/pip" -e VENV_DIR="${VENV_DIR}" -e SDK_DIR="${SDK_DIR}" -e REFRESH_VENV="${NEED_SDK_REFRESH}" -e INSTALL_HEAVY_ML_DEPS="${INSTALL_HEAVY_ML_DEPS:-false}" -w "${WORKSPACE}" "${PYTHON_IMAGE}" bash -s <<'EOF'
set -euo pipefail
if [ "${REFRESH_VENV}" = "true" ] || [ ! -x "${VENV_DIR}/bin/aegis-op" ]; then
    if [ ! -x "${VENV_DIR}/bin/python" ]; then
        python3 -m venv "${VENV_DIR}"
    fi
    "${VENV_DIR}/bin/pip" install --upgrade pip wheel setuptools cython
    "${VENV_DIR}/bin/pip" install --upgrade pyyaml pytest pydantic
    "${VENV_DIR}/bin/pip" install --force-reinstall --no-deps "${SDK_DIR}/runtime/unified-runtime"
fi
if [ "${INSTALL_HEAVY_ML_DEPS}" = "true" ]; then
    "${VENV_DIR}/bin/pip" install -r requirements-dev.txt
fi
"${VENV_DIR}/bin/aegis-op" --help >/dev/null
echo "Python environment ready: ${VENV_DIR}"
EOF
'''
                    }

                    def credId = params.GIT_CREDENTIALS_ID?.trim()
                    if (credId) {
                        withCredentials([usernamePassword(
                            credentialsId: credId,
                            usernameVariable: 'GIT_USER',
                            passwordVariable: 'GIT_PASS'
                        )]) {
                            runPrep()
                        }
                    } else {
                        runPrep()
                    }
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
PULL_FLAG=""
if docker image inspect "${PYTHON_IMAGE}" >/dev/null 2>&1; then PULL_FLAG="--pull=never"; fi
docker run --rm -i ${PULL_FLAG} --volumes-from "$(hostname)" -u "$(id -u):$(id -g)" -e HOME=/tmp -e VENV_DIR="${VENV_DIR}" -e RESOLVED_OPERATORS="${RESOLVED_OPERATORS}" -w "${WORKSPACE}" "${PYTHON_IMAGE}" bash -s <<'EOF'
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
PULL_FLAG=""
if docker image inspect "${PYTHON_IMAGE}" >/dev/null 2>&1; then PULL_FLAG="--pull=never"; fi
docker run --rm -i ${PULL_FLAG} --volumes-from "$(hostname)" -u "$(id -u):$(id -g)" -e HOME=/tmp -e VENV_DIR="${VENV_DIR}" -e RESOLVED_OPERATORS="${RESOLVED_OPERATORS}" -w "${WORKSPACE}" "${PYTHON_IMAGE}" bash -s <<'EOF'
set -euo pipefail
TEST_DIRS=""
for op in ${RESOLVED_OPERATORS}; do
    if [ -d "operators/${op}/tests" ]; then
        TEST_DIRS="${TEST_DIRS} operators/${op}/tests"
    fi
done
if [ -n "${TEST_DIRS}" ]; then
    echo ">>> Running pytest on:${TEST_DIRS}"
    "${VENV_DIR}/bin/pytest" ${TEST_DIRS} -v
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
PACK_IMG="${PYTHON_IMAGE}"
if [ "${COMPILE_MODE:-so}" = "so" ]; then
    PACK_IMG="${BUILDER_IMAGE}"
fi
PULL_FLAG=""
if docker image inspect "${PACK_IMG}" >/dev/null 2>&1; then PULL_FLAG="--pull=never"; fi
docker run --rm -i ${PULL_FLAG} --volumes-from "$(hostname)" -u "$(id -u):$(id -g)" -e HOME=/tmp -e VENV_DIR="${VENV_DIR}" -e RESOLVED_OPERATORS="${RESOLVED_OPERATORS}" -e ARCHIVE_FORMAT="${ARCHIVE_FORMAT:-zip}" -e PACK_BUNDLE="${PACK_BUNDLE:-true}" -e COMPILE_MODE="${COMPILE_MODE:-so}" -e BUILD_NUMBER="${BUILD_NUMBER:-0}" -w "${WORKSPACE}" "${PACK_IMG}" bash -s <<'EOF'
set -euo pipefail
BUNDLE_FLAGS=""
if [ "${PACK_BUNDLE}" = "true" ]; then
    BUNDLE_FLAGS="--bundle --bundle-name aegis-operators-bundle-b${BUILD_NUMBER}.zip"
fi
"${VENV_DIR}/bin/python" scripts/pack.py --format "${ARCHIVE_FORMAT}" --compile "${COMPILE_MODE}" --out-dir dist ${BUNDLE_FLAGS} ${RESOLVED_OPERATORS}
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
