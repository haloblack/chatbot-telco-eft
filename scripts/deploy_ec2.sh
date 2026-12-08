#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

NEW_IMAGE="${1:-}"
IMAGE_REPOSITORY="ghcr.io/haloblack/chatbot-telco-eft"

echo "========================================"
echo "CHATBOT TELCO EFT - DESPLIEGUE EC2"
echo "========================================"

if [[ ! "$NEW_IMAGE" =~ ^${IMAGE_REPOSITORY}:sha-[a-f0-9]{7,40}$ ]]; then
    echo "ERROR: Debe indicar una imagen valida identificada por commit."
    exit 1
fi

if [ ! -f .env ]; then
    echo "ERROR: No existe el archivo .env."
    exit 1
fi

if [ ! -f docker-compose.yml ]; then
    echo "ERROR: No existe docker-compose.yml."
    exit 1
fi

command -v docker >/dev/null
docker compose version >/dev/null

compose() {
    docker compose -f docker-compose.yml "$@"
}
persist_image() {
    local image="$1"
    local temp_file

    temp_file="$(mktemp .env.tmp.XXXXXX)" || return 1

    if ! awk -v image="$image" '
        BEGIN { found=0 }
        /^[[:space:]]*(export[[:space:]]+)?IMAGE_NAME[[:space:]]*=/ {
            if (!found) {
                print "IMAGE_NAME=" image
                found=1
            }
            next
        }
        { print }
        END {
            if (!found) {
                print "IMAGE_NAME=" image
            }
        }
    ' .env > "$temp_file"; then
        rm -f "$temp_file"
        return 1
    fi

    chmod 600 "$temp_file" || {
        rm -f "$temp_file"
        return 1
    }

    mv -f "$temp_file" .env || {
        rm -f "$temp_file"
        return 1
    }

    printf '%s\n' "$image" > .deployed-image || return 1

    echo "Version desplegada registrada correctamente."
}

check_health() {
    for attempt in $(seq 1 30); do
        if compose exec -T api python -c \
            "import json,urllib.request; d=json.load(urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=5)); assert d.get('status')=='ok'; assert d.get('components',{}).get('database')=='ok'; assert d.get('components',{}).get('rabbitmq')=='ok'" \
            >/dev/null 2>&1; then

            local worker_id
            worker_id="$(compose ps -q worker)"

            if [ -n "$worker_id" ] && \
                [ "$(docker inspect -f '{{.State.Running}}' "$worker_id")" = "true" ]; then
                echo "API y worker operativos."
                return 0
            fi
        fi

        echo "Comprobacion de salud: $attempt/30"
        sleep 5
    done

    return 1
}

echo "[1/6] Validando configuracion..."
export IMAGE_NAME="$NEW_IMAGE"
compose config --quiet

echo "[2/6] Identificando version anterior..."

OLD_API_CONTAINER="$(compose ps -q api)"
OLD_WORKER_CONTAINER="$(compose ps -q worker)"
OLD_IMAGE_ID=""

if [ -n "$OLD_API_CONTAINER" ] && [ -n "$OLD_WORKER_CONTAINER" ]; then
    OLD_IMAGE_ID="$(docker inspect -f '{{.Image}}' "$OLD_API_CONTAINER")"
    OLD_WORKER_IMAGE="$(docker inspect -f '{{.Image}}' "$OLD_WORKER_CONTAINER")"

    if [ "$OLD_IMAGE_ID" != "$OLD_WORKER_IMAGE" ]; then
        echo "ERROR: API y worker utilizan imagenes diferentes."
        exit 1
    fi

    ROLLBACK_IMAGE="${IMAGE_REPOSITORY}:rollback"
    docker tag "$OLD_IMAGE_ID" "$ROLLBACK_IMAGE"

elif [ -n "$OLD_API_CONTAINER" ] || [ -n "$OLD_WORKER_CONTAINER" ]; then
    echo "ERROR: Despliegue anterior incompleto."
    exit 1
fi

echo "[3/6] Descargando nueva imagen..."
compose pull api worker

echo "[4/6] Actualizando servicios..."

if compose up -d --no-build api worker && check_health; then

    echo "[5/6] Verificacion satisfactoria."

    echo "[6/6] Guardando version desplegada..."
    persist_image "$NEW_IMAGE"

    echo "DESPLIEGUE EXITOSO"
    echo "Imagen: $NEW_IMAGE"

else

    echo "ERROR: La nueva version no supero la validacion."

    if [ -n "$OLD_IMAGE_ID" ]; then
        echo "Ejecutando rollback..."

        export IMAGE_NAME="$ROLLBACK_IMAGE"

        if compose up -d --no-build --pull never api worker && check_health; then
            persist_image "$ROLLBACK_IMAGE"
            echo "ROLLBACK EXITOSO"
        else
            echo "ERROR CRITICO: El rollback requiere revision manual."
        fi
    else
        echo "No existe una version anterior para recuperar."
        compose stop api worker || true
    fi

    exit 1
fi