# Software side only (no Vivado/Vitis).
#   docker build -t tinychat-z2 -f docker/Dockerfile .
#   docker run --rm -v $PWD/weights:/weights tinychat-z2 [check|rebuild]
FROM python:3.10-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc g++ make git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /tinychat
COPY quantization/env/requirements.lock.txt /tmp/requirements.lock.txt
RUN pip install --no-cache-dir -r /tmp/requirements.lock.txt

COPY . /tinychat
RUN make -C verification/c_model headers run_model \
 && gcc -O2 -o quantization/golden/c/check_vectors quantization/golden/c/check_vectors.c -lm

ENTRYPOINT ["bash", "docker/run.sh"]
CMD ["check"]
