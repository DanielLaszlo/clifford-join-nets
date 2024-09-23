run:
	python -m hillord generate-o3-data

sync:
	watchexec --workdir . -r -- 'rsync -azP --exclude=.git --filter=":- /.gitignore" ./ localhost:/home/daniel/t/hillord/'


