test:
	python -m yalgebra.models.algebra.metric
	python -m yalgebra.models.algebra.algebra
	python -m yalgebra.models.layers.gp
	python -m yalgebra.models.layers.linear
	python -m yalgebra.models.layers.mvsilu

vast:
	apt install make

generate-default-configs:
	python -m yalgebra generate-default-configs

install:
	micromamba create --name yalgebra python=3.11 numpy --channel conda-forge
	pip install torch torchvision torchaudio
	pip install typer PyYaml h5py tqdm rich
	pip install pydantic_yaml
	pip install loguru icecream
	pip install comet_ml
	pip install python-dotenv
	
torch-cpu:
	pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
