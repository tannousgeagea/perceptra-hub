"""
Deep links into a job: GET /projects/{pid}/jobs/{job_id}/images/{image_id}/position.

    DATABASE_ENGINE=django.db.backends.sqlite3 python manage.py test jobs
"""
from types import SimpleNamespace

from django.contrib.auth import get_user_model
from django.test import TestCase, TransactionTestCase

from images.models import Image
from jobs.models import Job, JobImage
from organizations.models import Organization
from projects.models import Project, ProjectImage, ProjectType, Visibility
from storage.models import StorageProfile


class JobImagePositionApiTest(TransactionTestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from api.dependencies import get_project_context
        from api.routers.projects.queries import project_job_image_position

        user = get_user_model().objects.create_user(email="u@example.com", password="x")
        self.org = Organization.objects.create(name="Org", slug="org", owner=user)
        profile = StorageProfile.objects.create(organization=self.org, name="p", backend="local",
                                                config={"base_path": "/tmp"})
        self.project = Project.objects.create(
            name="p", organization=self.org,
            project_type=ProjectType.objects.create(name="Object Detection"),
            visibility=Visibility.objects.create(name="Private"),
        )
        self.job = Job.objects.create(project=self.project, name="Job 1")
        # 25 unannotated images, then 3 annotated: tabs and pages differ
        for i in range(28):
            image = Image.objects.create(
                image_id=f"img-{i}", organization=self.org, storage_profile=profile, storage_key=f"k{i}.jpg",
                name=f"{i}", original_filename=f"{i}.jpg", file_format="jpg", file_size=1, width=1, height=1,
                image_name=f"{i}",
            )
            pi = ProjectImage.objects.create(project=self.project, image=image, annotated=i >= 25)
            JobImage.objects.create(job=self.job, project_image=pi)

        app = FastAPI()
        app.include_router(project_job_image_position.router, prefix="/api/v1")
        app.dependency_overrides[get_project_context] = lambda: SimpleNamespace(project=self.project)
        self.client = TestClient(app)

    def position(self, image_id, job_id=None, limit=20):
        return self.client.get(
            f"/api/v1/projects/{self.project.project_id}/jobs/{job_id or self.job.id}/images/{image_id}/position",
            params={"limit": limit},
        )

    def test_page_and_index_within_the_images_status_tab(self):
        body = self.position("img-22").json()
        self.assertEqual((body["status"], body["index"], body["page"], body["total"]), ("unannotated", 23, 2, 25))
        self.assertEqual(body["job_name"], "Job 1")

        annotated = self.position("img-26").json()
        self.assertEqual((annotated["status"], annotated["index"], annotated["page"], annotated["total"]),
                         ("annotated", 2, 1, 3))

    def test_image_not_in_job_or_unknown_job(self):
        self.assertEqual(self.position("nope").status_code, 404)
        self.assertEqual(self.position("img-1", job_id=999999).status_code, 404)


class JobLifecycleTest(TestCase):
    """A job reaches review when its annotator approved every image, and is
    complete when a reviewer accepted them all (jobs.lifecycle)."""

    def setUp(self):
        user_model = get_user_model()
        self.annotator = user_model.objects.create_user(email="a@example.com", username="a", password="x")
        self.reviewer = user_model.objects.create_user(email="r@example.com", username="r", password="x")
        self.org = Organization.objects.create(name="Org", slug="org", owner=self.annotator)
        profile = StorageProfile.objects.create(organization=self.org, name="p", backend="local",
                                                config={"base_path": "/tmp"})
        self.project = Project.objects.create(
            name="p", organization=self.org,
            project_type=ProjectType.objects.create(name="Object Detection"),
            visibility=Visibility.objects.create(name="Private"),
        )
        with self.captureOnCommitCallbacks(execute=True):
            self.job = Job.objects.create(project=self.project, name="Job 1", assignee=self.annotator,
                                          status="assigned")
            self.images = []
            for i in range(2):
                image = Image.objects.create(
                    image_id=f"img-{i}", organization=self.org, storage_profile=profile, storage_key=f"k{i}.jpg",
                    name=f"{i}", original_filename=f"{i}.jpg", file_format="jpg", file_size=1, width=1,
                    height=1, image_name=f"{i}",
                )
                pi = ProjectImage.objects.create(project=self.project, image=image)
                JobImage.objects.create(job=self.job, project_image=pi)
                self.images.append(pi)

    def act(self, fn, *images):
        from django.utils import timezone

        with self.captureOnCommitCallbacks(execute=True):
            for pi in images:
                pi.refresh_from_db()
                fn(pi, timezone.now())
        self.job.refresh_from_db()
        return self.job.status

    def draw(self, pi, now):
        from annotations.models import Annotation, AnnotationClass, AnnotationGroup, AnnotationType

        group, _ = AnnotationGroup.objects.get_or_create(project=self.project, name="default")
        cls, _ = AnnotationClass.objects.get_or_create(annotation_group=group, class_id=0, name="thing")
        Annotation.objects.create(project_image=pi, annotation_class=cls, data=[0.1, 0.1, 0.2, 0.2],
                                  annotation_type=AnnotationType.objects.get_or_create(name="box")[0],
                                  annotation_source="manual", created_by=self.annotator)
        changed = pi.note_annotation_added()
        pi.save(update_fields=changed)

    def approve(self, pi, now):  # the annotator's Approve
        from api.routers.projects.queries.project_image_update import _apply_review
        _apply_review(pi, True, None, self.annotator, now)

    def accept(self, pi, now):  # a reviewer's Accept
        from api.routers.projects.queries.project_image_update import _accept
        _accept(pi, self.reviewer, now)

    def send_back(self, pi, now):
        from api.routers.projects.queries.project_image_update import _apply_review
        _apply_review(pi, False, "missed one", self.reviewer, now)

    def resubmit(self, pi, now):
        pi.resubmit(user=self.annotator, now=now)
        pi.save(update_fields=['annotated', 'reviewed', 'status', 'metadata', 'updated_at'])

    def test_boxes_alone_keep_the_job_with_its_annotator(self):
        self.assertEqual(self.act(self.draw, *self.images), "assigned")

    def test_review_starts_once_every_image_is_approved(self):
        self.act(self.draw, *self.images)
        self.assertEqual(self.act(self.approve, self.images[0]), "assigned")
        self.assertEqual(self.act(self.approve, self.images[1]), "in_review")

    def test_complete_once_a_reviewer_accepted_every_image(self):
        self.act(self.draw, *self.images)
        self.act(self.approve, *self.images)
        self.assertEqual(self.act(self.accept, self.images[0]), "in_review")
        self.assertEqual(self.act(self.accept, self.images[1]), "completed")
        self.images[1].refresh_from_db()
        self.assertEqual((self.images[1].status, self.images[1].reviewed_by), ("approved", self.reviewer))

    def test_sent_back_and_resubmitted(self):
        self.act(self.draw, *self.images)
        self.act(self.approve, *self.images)
        self.assertEqual(self.act(self.send_back, self.images[0]), "assigned")
        self.assertEqual(self.act(self.resubmit, self.images[0]), "in_review")

    def merge(self, *jobs, **kwargs):
        from api.routers.jobs.queries.job_merge import merge_jobs
        from api.routers.jobs.schemas import JobMergeRequest

        with self.captureOnCommitCallbacks(execute=True):
            return merge_jobs(self.project, JobMergeRequest(job_ids=[j.id for j in jobs], **kwargs),
                              user=self.reviewer)

    def new_job(self, name, *images):
        job = Job.objects.create(project=self.project, name=name)
        for pi in images:
            JobImage.objects.create(job=job, project_image=pi)
        return job

    def test_merge_moves_images_into_the_oldest_job(self):
        profile = StorageProfile.objects.get(organization=self.org)
        image = Image.objects.create(
            image_id="img-x", organization=self.org, storage_profile=profile, storage_key="kx.jpg",
            name="x", original_filename="x.jpg", file_format="jpg", file_size=1, width=1, height=1, image_name="x",
        )
        extra = ProjectImage.objects.create(project=self.project, image=image)
        # Job 2 shares an image with Job 1 and brings one of its own.
        second = self.new_job("Job 2", self.images[0], extra)

        result = self.merge(second, self.job, name="Merged")
        self.job.refresh_from_db()
        second.refresh_from_db()
        self.assertEqual((self.job.name, self.job.image_count, self.job.assignee), ("Merged", 3, self.annotator))
        self.assertEqual(result["images_moved"], 1)
        self.assertFalse(second.is_active)
        self.assertEqual(JobImage.objects.filter(job=self.job, is_active=True).count(), 3)
        self.assertEqual(JobImage.objects.filter(project_image=self.images[0], is_active=True).count(), 1)

    def test_merged_job_status_follows_its_images(self):
        self.act(self.draw, *self.images)
        self.act(self.approve, *self.images)
        self.assertEqual(self.job.status, "in_review")
        pending = self.new_job("Job 2")
        pi = self.images[1]
        JobImage.objects.filter(job=self.job, project_image=pi).delete()
        JobImage.objects.create(job=pending, project_image=pi)
        self.act(self.send_back, pi)  # Job 2 has work left
        self.merge(self.job, pending)
        self.job.refresh_from_db()
        self.assertEqual(self.job.status, "assigned")

    def test_merge_refuses_split_and_foreign_jobs(self):
        from fastapi import HTTPException

        sliced = self.new_job("Old")
        Job.objects.filter(pk=sliced.pk).update(status="sliced")
        with self.assertRaises(HTTPException) as ctx:
            self.merge(self.job, sliced)
        self.assertEqual(ctx.exception.status_code, 400)
        with self.assertRaises(HTTPException) as ctx:
            self.merge(self.job, SimpleNamespace(id=999999))
        self.assertEqual(ctx.exception.status_code, 404)

    def test_full_save_keeps_an_accepted_image_accepted(self):
        self.act(self.draw, self.images[0])
        self.act(self.approve, self.images[0])
        self.act(self.accept, self.images[0])
        pi = self.images[0]
        pi.refresh_from_db()
        pi.save()  # full_clean() derives the status from the flags
        pi.refresh_from_db()
        self.assertEqual(pi.status, "approved")
