"""AgriVision Studio backend integration tests.

Requires MongoDB (same gate as the other integration tests:
``AGRIVISION_RUN_INTEGRATION=1``). They exercise the real FastAPI app with
``httpx``/``TestClient`` against a purpose-built FiftyOne dataset, so the
bugs that kept the backend from booting (nonexistent FiftyOne APIs, broken
URLs, curation round-trips) cannot regress silently.
"""

from __future__ import annotations

import csv
import os
import tempfile
import time
import unittest
from pathlib import Path
from uuid import uuid4

import cv2
import fiftyone as fo
import numpy as np
from fastapi.testclient import TestClient

from studio.backend.app.main import app

_LABELS_CSV_COLUMNS = {
    "filename",
    "split",
    "disease",
    "condition",
    "task",
    "source_dataset",
    "source_url",
}


@unittest.skipUnless(os.environ.get("AGRIVISION_RUN_INTEGRATION") == "1", "Requires MongoDB")
class StudioBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.name = f"studio-test-{uuid4().hex}"
        cls.client = TestClient(app)
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.rng = np.random.default_rng(7)

        cls.dataset = fo.Dataset(cls.name)
        cls.addClassCleanup(cls._delete_dataset)
        for index in range(4):
            path = cls.root / f"sample-{index}.jpg"
            cv2.imwrite(str(path), cls.rng.integers(20, 230, (64, 80, 3), dtype=np.uint8))
            sample = fo.Sample(filepath=str(path))
            sample.tags = ["train"]
            sample["source_dataset"] = "mock"
            sample["source_url"] = "https://example.org/mock"
            sample["source_label"] = "healthy" if index % 2 else "diseased"
            sample["normalized_label"] = sample["source_label"]
            sample["normalized_labels"] = [sample["source_label"]]
            if index < 2:
                sample["task_type"] = "classification"
                sample["ground_truth_classification"] = fo.Classification(
                    label=sample["source_label"]
                )
            else:
                sample["task_type"] = "detection"
                sample["ground_truth_detections"] = fo.Detections(
                    detections=[
                        fo.Detection(
                            label=sample["source_label"], bounding_box=[0.1, 0.2, 0.5, 0.4]
                        )
                    ]
                )
            sample["curation"] = fo.DynamicEmbeddedDocument(status="kept")
            cls.dataset.add_sample(sample)
        cls.dataset.save()

    @classmethod
    def _delete_dataset(cls):
        try:
            fo.delete_dataset(cls.name)
        except Exception:
            pass

    # -- health / datasets ---------------------------------------------------
    def test_health(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertGreaterEqual(body["datasets"], 1)

    def test_list_datasets_contains_fixture(self):
        response = self.client.get("/api/datasets")
        self.assertEqual(response.status_code, 200)
        self.assertIn(self.name, response.json())

    def test_dataset_summary_counts(self):
        response = self.client.get(f"/api/datasets/{self.name}")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["total"], 4)
        self.assertEqual(body["kept"], 4)
        self.assertEqual(body["splits"], {"train": 4})
        self.assertEqual(body["classes"], {"diseased": 2, "healthy": 2})
        self.assertEqual(body["task_types"], {"classification": 2, "detection": 2})

    def test_unknown_dataset_404(self):
        response = self.client.get("/api/datasets/does-not-exist-xyz")
        self.assertEqual(response.status_code, 404)

    # -- samples ---------------------------------------------------------------
    def test_list_samples_pagination(self):
        response = self.client.get(
            f"/api/datasets/{self.name}/samples", params={"page": 1, "page_size": 2}
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["total"], 4)
        self.assertEqual(len(body["items"]), 2)
        self.assertEqual(body["items"][0]["curation_status"], "kept")
        # The backend is served same-origin (vite proxy), so converters are
        # called without a base_url and thumbnail_url/image_url stay None;
        # the frontend builds the URL from the dataset name + sample id.
        self.assertIsNone(body["items"][0]["thumbnail_url"])

    def test_sample_detail_and_image(self):
        listing = self.client.get(f"/api/datasets/{self.name}/samples").json()
        sample_id = listing["items"][0]["id"]
        detail = self.client.get(f"/api/datasets/{self.name}/samples/{sample_id}")
        self.assertEqual(detail.status_code, 200)
        body = detail.json()
        self.assertIn(body["curation"]["status"], {"kept", "review", "removed"})
        self.assertIsNone(body["image_url"])
        image = self.client.get(f"/api/datasets/{self.name}/samples/{sample_id}/image")
        self.assertEqual(image.status_code, 200)
        self.assertEqual(image.headers["content-type"], "image/jpeg")
        self.assertGreater(len(image.content), 0)

    def test_thumbnail_is_downscaled_and_cached(self):
        import cv2
        import numpy as np

        listing = self.client.get(f"/api/datasets/{self.name}/samples").json()
        sample_id = listing["items"][0]["id"]
        first = self.client.get(f"/api/datasets/{self.name}/samples/{sample_id}/thumbnail")
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.headers["content-type"], "image/jpeg")
        # The fixture image is 80x64; the thumbnail must be a decodable JPEG
        # no larger than the configured edge, and served from the cache on
        # the second request (identical bytes).
        decoded = cv2.imdecode(np.frombuffer(first.content, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertLessEqual(max(decoded.shape[:2]), 320)
        second = self.client.get(f"/api/datasets/{self.name}/samples/{sample_id}/thumbnail")
        self.assertEqual(second.content, first.content)

    def test_sample_404(self):
        response = self.client.get(f"/api/datasets/{self.name}/samples/nonexistent-id")
        self.assertEqual(response.status_code, 404)

    # -- curation round-trip ----------------------------------------------------
    def test_curation_patch_roundtrip(self):
        listing = self.client.get(f"/api/datasets/{self.name}/samples").json()
        sample_id = listing["items"][0]["id"]

        patched = self.client.patch(
            f"/api/datasets/{self.name}/samples/{sample_id}", params={"status": "removed"}
        )
        self.assertEqual(patched.status_code, 200)
        self.assertEqual(patched.json()["curation_status"], "removed")

        filtered = self.client.get(
            f"/api/datasets/{self.name}/samples", params={"status": "removed"}
        ).json()
        self.assertEqual(filtered["total"], 1)
        self.assertEqual(filtered["items"][0]["id"], sample_id)

        restored = self.client.patch(
            f"/api/datasets/{self.name}/samples/{sample_id}", params={"status": "kept"}
        )
        self.assertEqual(restored.status_code, 200)
        self.assertEqual(restored.json()["curation_status"], "kept")

    def test_curation_invalid_status_422(self):
        listing = self.client.get(f"/api/datasets/{self.name}/samples").json()
        sample_id = listing["items"][0]["id"]
        response = self.client.patch(
            f"/api/datasets/{self.name}/samples/{sample_id}", params={"status": "bogus"}
        )
        self.assertEqual(response.status_code, 422)

    def test_label_update(self):
        listing = self.client.get(f"/api/datasets/{self.name}/samples").json()
        sample_id = listing["items"][0]["id"]
        original = self.dataset[sample_id]["source_label"]
        response = self.client.patch(
            f"/api/datasets/{self.name}/samples/{sample_id}/labels",
            json={"classification_label": "peach_leaf_curl"},
        )
        self.assertEqual(response.status_code, 200)
        detail = self.client.get(f"/api/datasets/{self.name}/samples/{sample_id}").json()
        self.assertEqual(detail["normalized_label"], "peach_leaf_curl")
        # Restore for other tests.
        self.client.patch(
            f"/api/datasets/{self.name}/samples/{sample_id}/labels",
            json={"classification_label": str(original)},
        )

    # -- export ---------------------------------------------------------------
    def test_export_preview(self):
        response = self.client.get(
            f"/api/datasets/{self.name}/export-preview", params={"layout": "unified"}
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["classification_images"], 2)
        self.assertEqual(body["detection_images"], 2)
        self.assertLessEqual(len(body["labels_csv_preview"]), 100)

    def test_export_unified_produces_agrifed_bundle(self):
        with tempfile.TemporaryDirectory() as target:
            started = self.client.post(
                f"/api/datasets/{self.name}/export",
                json={"layout": "unified", "target_dir": target},
            )
            self.assertEqual(started.status_code, 202)
            job_id = started.json()["id"]

            job = None
            for _ in range(60):
                job = self.client.get(
                    f"/api/datasets/{self.name}/export-jobs/{job_id}"
                ).json()
                if job["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.5)
            self.assertIsNotNone(job)
            self.assertEqual(job["status"], "completed", job.get("error"))

            export_dir = Path(job["export_dir"])
            self.assertTrue(export_dir.is_dir())

            # 1. AgriFed contract: exact 7 columns.
            labels_csv = export_dir / "annotations" / "labels.csv"
            self.assertTrue(labels_csv.is_file())
            with labels_csv.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(set(reader.fieldnames or []), _LABELS_CSV_COLUMNS)
                rows = list(reader)
            self.assertEqual(len(rows), 4)

            # 2. Every row resolves to an image under the bundle
            #    (AgriFed sample_path logic).
            for row in rows:
                classification = (
                    export_dir / "dataset" / row["split"] / row["disease"] / row["filename"]
                )
                detection = (
                    export_dir / "detection" / row["split"] / "images" / row["filename"]
                )
                self.assertTrue(
                    classification.is_file() or detection.is_file(),
                    f"missing image for {row['filename']}",
                )

            # 3. YOLO labels exist for the detection rows.
            yolo_dir = export_dir / "detection" / "train" / "labels"
            self.assertTrue(yolo_dir.is_dir())
            txt_files = list(yolo_dir.glob("*.txt"))
            self.assertEqual(len(txt_files), 2)

            # 4. Job status endpoint reflects the result.
            final = self.client.get(
                f"/api/datasets/{self.name}/export-jobs/{job_id}"
            ).json()
            self.assertEqual(final["status"], "completed")
            self.assertEqual(final["classification_images"], 2)
            self.assertEqual(final["detection_images"], 2)

    def test_export_unknown_layout_400(self):
        with tempfile.TemporaryDirectory() as target:
            response = self.client.post(
                f"/api/datasets/{self.name}/export",
                json={"layout": "bogus", "target_dir": target},
            )
            self.assertEqual(response.status_code, 400)

    def test_export_job_404(self):
        response = self.client.get(f"/api/datasets/{self.name}/export-jobs/unknown-job")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
