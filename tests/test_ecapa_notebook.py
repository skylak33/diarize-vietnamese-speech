import ast
import json
from pathlib import Path

import pytest


NOTEBOOK = Path(__file__).resolve().parents[1] / 'kaggle/ECAPA_Kaggle.ipynb'


def code_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    return {cell['id']: ''.join(cell['source']) for cell in notebook['cells']
            if cell['cell_type'] == 'code'}


def test_notebook_syntax():
    for code in code_cells().values():
        ast.parse(code)
    # A literal backslash+n would put both package pins on a single line.
    tree = ast.parse(code_cells()['ecapa-03'])
    constants = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)]
    assert '\n' in constants and '\\n' not in constants


def test_notebook_patch_is_idempotent_and_rejects_unknown_source(tmp_path):
    path = tmp_path / 'models/ecapa_tdnn.py'
    path.parent.mkdir()
    old = 'out = self.relu(self.bn1(self.conv1(x)))'
    new = 'out = self.bn1(self.relu(self.conv1(x)))'
    path.write_text(old, encoding='utf-8')
    code = code_cells()['ecapa-fix-block-order']
    for _ in range(2):
        exec(code, {'DST': tmp_path})
        assert path.read_text(encoding='utf-8') == new
    path.write_text('unknown implementation', encoding='utf-8')
    with pytest.raises(RuntimeError, match='Unknown encoder'):
        exec(code, {'DST': tmp_path})
    assert path.read_text(encoding='utf-8') == 'unknown implementation'


def test_setup_uses_extracted_project_and_vlsp_without_extra_files(tmp_path, monkeypatch):
    inputs = tmp_path / "input"
    project = inputs / "code"
    vlsp = inputs / "corpus" / "data"
    trial = vlsp / "metadata/test/labels/public_test_pairs_with_label.txt"
    trial.parent.mkdir(parents=True)
    trial.touch()
    for folder in ("models", "train", "eval", "diarize", "utils", "experiments",
                   "configs", "tests", "kaggle", "exps/exp1/model"):
        (project / folder).mkdir(parents=True)
    for name in ("train/run.py", "requirements.txt", "requirements-dev.txt", "pytest.ini",
                 "exps/exp1/model/model_0034.model", "kaggle/ECAPA_Kaggle.ipynb",
                 "kaggle/ViYT_Diar_DER.ipynb"):
        (project / name).touch()

    cells = code_cells()
    setup = cells["ecapa-01"].replace("Path('/kaggle/input')", "inputs").replace(
        "Path('/kaggle/working/ECAPA')", "destination")
    destination = tmp_path / "work"
    namespace = {"inputs": inputs, "destination": destination}
    monkeypatch.chdir(tmp_path)
    exec(setup, namespace)
    assert namespace["TRIALS"] == trial
    assert namespace["SRC"] == project
    exec(cells["ecapa-02"], namespace)
    assert (destination / "exps/exp1/model/model_0034.model").is_file()
    assert (destination / "kaggle/ViYT_Diar_DER.ipynb").is_file()
    assert (destination / "kaggle/ECAPA_Kaggle.ipynb").is_file()
