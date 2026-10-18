# docker build -t mvbasnn .
# docker run --rm mvbasnn                      # tests
# docker run --rm --gpus all mvbasnn bash      # gpu shell for the experiment scripts

FROM condaforge/miniforge3:24.11.3-2

ENV KMP_DUPLICATE_LIB_OK=TRUE \
    PYTHONIOENCODING=utf-8 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /workspace

# deps layer first
COPY environment.yml pyproject.toml README.md /workspace/
COPY src /workspace/src
RUN conda env create -f environment.yml && conda clean -afy

COPY . /workspace

ENV PATH=/opt/conda/envs/mvbasnn/bin:$PATH
ENV CONDA_DEFAULT_ENV=mvbasnn
# the src/ modules walk up to pyproject.toml for the root; set it anyway
ENV MVBA_REPO_ROOT=/workspace PYTHONPATH=/workspace/src

COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["test"]
