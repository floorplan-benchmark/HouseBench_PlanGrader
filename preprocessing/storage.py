"""Immutable batch/case publishing: write completely into a same-volume staging directory, then atomically rename."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .frozen import digest
from .geometry_rules import require


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_once(path,value):
    path=path.resolve()
    require(not path.is_relative_to(Path(__file__).resolve().parent),'Outputs must not be written inside the preprocessing package directory')
    path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if path.exists():
        require(read(path)==value,f'Refusing to overwrite frozen file: {path}');return
    with path.open('x',encoding='utf-8') as file:file.write(text)


def file_digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def files(root):
    return {p.relative_to(root).as_posix():file_digest(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p!=root/'state.json'}


def transaction(output,fingerprint,populate):
    output=output.resolve()
    require(not output.is_relative_to(Path(__file__).resolve().parent),'Output directory must not be inside the preprocessing package directory')
    if output.exists() and any(output.iterdir()):
        require((output/'state.json').is_file(),'Existing directory is not a complete frozen release; use a new output directory')
        state=read(output/'state.json')
        require(state.get('fingerprint')==fingerprint,'Existing batch/case inputs or configuration differ; refusing to write in place, create a new version')
        require(state.get('files')==files(output),'Frozen directory has missing, extra, or modified files; refusing to reuse')
        return state['exit_code']
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.preprocessing-',dir=output.parent)).resolve()
    try:
        code=populate(stage)
        write_once(stage/'state.json',dict(schema='immutable_output/1.0',fingerprint=fingerprint,files=files(stage),exit_code=code))
        # Never overwrite an already published directory; allow a pre-created empty directory.
        if output.exists():
            require(not any(output.iterdir()),'Output directory was populated by another process; refusing to overwrite')
            output.rmdir()
        os.rename(stage,output)
        return code
    finally:
        if stage.exists():
            require(stage.parent==output.parent and stage.name.startswith('.preprocessing-'),'Staging cleanup path is out of bounds')
            shutil.rmtree(stage)
