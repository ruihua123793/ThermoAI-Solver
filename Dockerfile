FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . .
RUN python -m pip install --no-cache-dir .
RUN cmake -S . -B /tmp/thermoai-cli -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DTHERMOAI_BUILD_PYTHON=OFF -DTHERMOAI_BUILD_CLI=ON \
    && cmake --build /tmp/thermoai-cli --parallel 2 \
    && cmake --install /tmp/thermoai-cli --prefix /usr/local --component runtime \
    && rm -rf /tmp/thermoai-cli
WORKDIR /work
CMD ["thermoai_cli"]

