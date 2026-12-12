"""Integration test using temporary untrained weights, never registered in the running demo."""
import hashlib
import json
import os
import tempfile
from pathlib import Path


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        os.environ['VISTA_DATABASE_URL'] = f"sqlite:///{(root / 'test.db').as_posix()}"
        os.environ['VISTA_STORAGE_DIR'] = str(root / 'storage')
        os.environ['VISTA_MODEL_ROOT'] = str(root)
        os.environ['VISTA_MODEL_REGISTRY'] = str(root / 'registry.json')
        import cv2
        import numpy as np
        import torch
        from fastapi.testclient import TestClient
        from safetensors.torch import save_file
        from vista_ml.models import build_model
        from app.api import app
        from app.db import Base, engine
        from app.worker import claim_job, process_job
        torch.set_num_threads(2)
        Base.metadata.create_all(engine)
        client = TestClient(app)
        entries = []
        for architecture in ['cnn_lstm', 'c3d']:
            model = build_model(architecture)
            path = root / f'{architecture}.safetensors'
            save_file(model.state_dict(), str(path))
            entries.append(dict(model_id=architecture, version='integration-test-only', architecture=architecture,
                                artifact=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                training_manifest_sha256='generated-test-fixture-not-a-trained-benchmark',
                                frames=4, size=32, threshold=0.0, metrics=None))
        (root / 'registry.json').write_text(json.dumps(entries))
        source = root / 'video.mp4'
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 4, (32, 32))
        assert writer.isOpened()
        for frame in range(12):
            writer.write(np.full((32, 32, 3), frame * 10, dtype=np.uint8))
        writer.release()
        with source.open('rb') as stream:
            response = client.post('/api/v1/videos', files={'file': ('generated.mp4', stream, 'video/mp4')})
        assert response.status_code == 201, response.text
        video_id = response.json()['id']
        for entry in entries:
            response = client.post('/api/v1/analyses', json={'video_id':video_id, 'model_id':entry['model_id'],
                                                           'model_version':entry['version']})
            assert response.status_code == 202, response.text
            job_id = response.json()['id']
            owner = entry['model_id']
            assert claim_job(owner) == job_id
            process_job(job_id, owner)
            assert client.get(f'/api/v1/analyses/{job_id}').json()['status'] == 'COMPLETED'
            history = client.get(f'/api/v1/analyses/{job_id}/predictions').json()
            assert history['available'] and history['items']
            incidents = client.get('/api/v1/incidents').json()['items']
            own = [i for i in incidents if i['job_id'] == job_id]
            assert len(own) == 1
            assert own[0]['model_id'] == entry['model_id']
            assert client.get(f"/api/v1/incidents/{own[0]['id']}/clip").status_code == 200
        assert client.delete(f'/api/v1/videos/{video_id}').status_code == 204
        engine.dispose()
        print('PASS: both real architectures traverse API -> worker -> inference -> scores -> incident -> clip (temporary untrained test weights only)')


if __name__ == '__main__':
    main()
