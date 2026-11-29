"""PDF ingestion tests generate local synthetic PDFs, with no external files."""
import base64
import hashlib
import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from modelforge.backend.api import create_app
from modelforge.core.runtime import ModelForgeCore


def pdf_bytes(pages, encrypted=False):
    from pypdf import PdfWriter
    from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
        page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
        stream = DecodedStreamObject()
        stream.set_data(('BT /F1 12 Tf 20 250 Td (' + text + ') Tj ET').encode('ascii'))
        page[NameObject('/Contents')] = writer._add_object(stream)
    if encrypted:
        writer.encrypt('synthetic-password')
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def test_pdf_extracts_real_text_and_pins_original_hash(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        project = core.projects.create_project('synthetic PDF')
        raw = pdf_bytes(['Alpha learning record', 'Beta evaluation record', 'Gamma testing record', 'Delta extra record'])
        ds = core.datasets.ingest_dataset(project.id, 'pdf', raw, fmt='pdf', license_name='synthetic', seed=42)
        split = core.datasets.load_splits(ds['id'])
        assert len(split['train']) + len(split['val']) + len(split['test']) == 4
        assert 'Alpha learning record' in sum(split.values(), [])
        assert ds['provenance']['source_sha256'] == hashlib.sha256(raw).hexdigest()
        assert 'pdf_text_extraction' in ds['provenance']['transformations']
        core.datasets.validate_training_splits(split)
    finally:
        core.shutdown()


def test_pdf_bad_encrypted_empty_and_limits(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        project = core.projects.create_project('PDF reject')
        for data, reason in [(b'not a pdf', 'Not a PDF'), (pdf_bytes(['hello'], encrypted=True), 'Encrypted'),
                             (pdf_bytes(['']), 'no extractable text'), (b'%PDF-' + b'a' * (10*1024*1024), '10 MiB')]:
            with pytest.raises(ValueError, match=reason):
                core.datasets.ingest_dataset(project.id, 'pdf', data, fmt='pdf')
    finally:
        core.shutdown()


def test_pdf_api_and_cli_require_rights(tmp_path, capsys):
    from modelforge.cli.main import main
    home = tmp_path / 'home'
    core = ModelForgeCore(home_dir=home)
    raw = pdf_bytes(['one synthetic page', 'two synthetic page', 'three synthetic page'])
    try:
        project = core.projects.create_project('PDF API')
        with TestClient(create_app(core=core)) as client:
            data = {'project_id':project.id, 'name':'pdf', 'content_base64':base64.b64encode(raw).decode()}
            assert client.post('/api/v1/datasets/pdf', json=data).status_code == 400
            data['rights_confirmed'] = True
            assert client.post('/api/v1/datasets/pdf', json=data, headers={'origin':'https://evil.example'}).status_code == 403
            response = client.post('/api/v1/datasets/pdf', json=data)
            assert response.status_code == 200, response.text
            assert response.json()['provenance']['source_sha256'] == hashlib.sha256(raw).hexdigest()
            data['content_base64'] = 'not!base64'
            assert client.post('/api/v1/datasets/pdf', json=data).status_code == 400
    finally:
        core.shutdown()
    path = tmp_path / 'synthetic.pdf'; path.write_bytes(raw)
    args = ['--home', str(home), 'dataset', 'import-pdf', '--project', project.id, '--file', str(path)]
    assert main(args) == 1
    capsys.readouterr()
    assert main(args + ['--confirm-rights', '--license', 'synthetic']) == 0
    assert json.loads(capsys.readouterr().out)['format'] == 'pdf'


def test_pdf_page_limit_and_mixed_scanned_document_fail_closed(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    try:
        project = core.projects.create_project('page-limit')
        with pytest.raises(ValueError, match='100 page'):
            core.datasets.ingest_dataset(project.id, 'large', pdf_bytes(['text'] * 101), fmt='pdf')
        with pytest.raises(ValueError, match='page 2.*no extractable text'):
            core.datasets.ingest_dataset(project.id, 'mixed', pdf_bytes(['normal text', '']), fmt='pdf')
    finally:
        core.shutdown()
