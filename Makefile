sync:
	watchexec --workdir . -r -- 'rsync -azP --exclude=.git --filter=":- /.gitignore" ./ localhost:/home/daniel/t/hillord/'


