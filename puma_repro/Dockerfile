FROM python:2.7@sha256:cfa62318c459b1fde9e0841c619906d15ada5910d625176e24bf692cf8a2601d
RUN pip install numpy==1.16.6 matplotlib==2.2.5 cryptography==3.3.2
RUN git clone https://github.com/Aayush-Ankit/puma-simulator.git /work/puma-simulator \
 && git -C /work/puma-simulator checkout -q a206f75 \
 && git clone https://github.com/illinois-impact/puma-compiler.git /work/puma-compiler \
 && git -C /work/puma-compiler checkout -q 7c72869
COPY make_config.py run.sh /kit/
CMD ["bash", "/kit/run.sh", "/work/puma-simulator", "/work/puma-compiler"]
