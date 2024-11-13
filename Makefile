test:
	python -m yalgebra.models.algebra.metric
	python -m yalgebra.models.algebra.algebra
	python -m yalgebra.models.layers.gp
	python -m yalgebra.models.layers.linear
	python -m yalgebra.models.layers.mvsilu

install:
	micromamba create --name yalgebra python=3.12 numpy --channel conda-forge
	pip install typer PyYaml h5py tqdm scikit-learn
	pip install jaxtyping
	pip install loguru

torch-cpu:
	pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
torch-gpu:
	pip3 install torch torchvision torchaudio

run:
	python -m yalgebra generate-o3-data

# sync:
# 	watchexec --workdir . -r -- 'rsync -azP --exclude=.git --filter=":- /.gitignore" ./ localhost:/home/daniel/t/yalgebra/'
