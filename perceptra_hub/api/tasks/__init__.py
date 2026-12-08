from . import (
    annotation_audit, 
    dataset_export,
    activity,
    notifications,
    fleet,
    # Workers only know the tasks imported here (autodiscover loads this package):
    # without these the hourly retraining check, the champion/challenger
    # comparison and the daily metric snapshot were rejected as unregistered.
    retraining,
    champion_challenger,
    inference_jobs,
)
from .evaluation import alert, metric_snapshot