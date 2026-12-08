# celery_config.py

import os
from kombu import Queue
from celery.schedules import crontab


def route_task(name, args, kwargs, options, task=None, **kw):
    """Route tasks to queues based on task name prefix (e.g., 'alarm:task' -> 'alarm' queue)"""
    if ":" in name:
        queue, _ = name.split(":", 1)
        return {"queue": queue}
    return {"queue": "celery"}


# Environment variables
RABBITMQ_HOST = os.getenv('RABBITMQ_HOST', 'localhost')
RABBITMQ_PORT = os.getenv('RABBITMQ_PORT', '5672')
RABBITMQ_USER = os.getenv('RABBITMQ_USER', 'guest')
RABBITMQ_PASS = os.getenv('RABBITMQ_PASS', 'guest')
CELERY_ENV = os.getenv('CELERY_CONFIG', 'development')

class BaseConfig:
    """Base Celery configuration"""
    
    # Broker & Backend
    CELERY_BROKER_URL = os.getenv(
        "CELERY_BROKER_URL",
        f"amqp://{RABBITMQ_USER}:{RABBITMQ_PASS}@{RABBITMQ_HOST}:{RABBITMQ_PORT}//"
    )
    result_backend = os.getenv("CELERY_RESULT_BACKEND", "rpc://")
    
    # Serialization
    accept_content = ['json', 'pickle']
    task_serializer = 'pickle'
    result_serializer = 'pickle'
    
    # Timezone
    timezone = 'UTC'
    CELERY_ENABLE_UTC = True
    
    # Task routing
    CELERY_TASK_ROUTES = (route_task,)
    
    # Queues - Add your custom queues here
    CELERY_TASK_QUEUES = (
        Queue("celery"),           # Default queue
        Queue("cleanup"),          # Cleanup tasks
        Queue("kpi_computation"),  # KPI computation
        Queue("maintenance"),      # Maintenance tasks
        Queue("similarity"),       # Perceptual-similarity scans
        Queue("seg_inference"),    # SAM auto-segmentation tasks
        Queue("auto_annotate"),    # Model-based auto-annotation
        Queue("evaluation"),       # Champion/challenger evaluation
    )
    
    # Performance
    CELERY_WORKER_PREFETCH_MULTIPLIER = 1
    CELERY_WORKER_MAX_TASKS_PER_CHILD = 1000
    
    # Task results
    CELERY_RESULT_EXPIRES = 3600  # 1 hour
    result_persistent = False
    CELERY_TASK_TRACK_STARTED = True
    
    # Events
    CELERY_WORKER_SEND_TASK_EVENTS = False
    CELERY_TASK_SEND_SENT_EVENT = False
    
    # Time limits (seconds)
    CELERY_TASK_SOFT_TIME_LIMIT = 300   # 5 minutes
    CELERY_TASK_TIME_LIMIT = 600        # 10 minutes
    
    # Task execution
    CELERY_TASK_ACKS_LATE = True
    CELERY_TASK_REJECT_ON_WORKER_LOST = True
    
    # Beat schedule
    CELERY_BEAT_SCHEDULE = {        
    # Real-time aggregations
    'aggregate-hourly-metrics': {
        'task': 'api.tasks.activity.aggregate_hourly_metrics',
        'schedule': crontab(minute=5),  # Every hour at :05
        'options': {
            "queue": 'activity'
        }
    },
    
    'aggregate-daily-metrics': {
        'task': 'api.tasks.activity.aggregate_daily_metrics',
        'schedule': crontab(hour=0, minute=5),  # Daily at 00:05
        'options': {
            "queue": 'activity'
        }
    },
    
    'aggregate-weekly-metrics': {
        'task': 'api.tasks.activity.aggregate_weekly_metrics',
        'schedule': crontab(day_of_week=1, hour=1, minute=0),  # Monday 01:00
        'options': {
            "queue": 'activity'
        }
    },
    
    'aggregate-monthly-metrics': {
        'task': 'api.tasks.activity.aggregate_monthly_metrics',
        'schedule': crontab(day_of_month=1, hour=2, minute=0),  # 1st of month 02:00
        'options': {
            "queue": 'activity'
        }
    },
    
    # Project metrics
    'compute-project-metrics': {
        'task': 'api.tasks.activity.compute_all_project_metrics',
        'schedule': crontab(minute='*/15'),  # Every 15 minutes
        'options': {
            "queue": 'activity'
        }
    },
    
    # Cleanup
    'cleanup-old-sessions': {
        'task': 'api.tasks.activity.cleanup_old_sessions',
        'schedule': crontab(minute=30),  # Every hour at :30
        'options': {
            "queue": 'activity'
        }
    },
    
    'cleanup-old-events': {
        'task': 'api.tasks.activity.cleanup_old_events',
        'schedule': crontab(hour=3, minute=0),  # Daily at 03:00
        'options': {
            "queue": 'activity'
        }
    },

    'prune-read-notifications': {
        'task': 'api.tasks.notifications.prune_read_notifications',
        'schedule': crontab(hour=3, minute=15),  # Daily at 03:15
        'options': {
            "queue": 'activity'
        }
    },
    
    # Materialized views
    'refresh-materialized-views': {
        'task': 'api.tasks.activity.refresh_materialized_views',
        'schedule': crontab(minute='0,30'),  # Every 30 minutes
        'options': {
            "queue": 'activity'
        }
    },
    
    # Reports
    'weekly-reports': {
        'task': 'api.tasks.activity.generate_weekly_reports',
        'schedule': crontab(day_of_week=1, hour=6, minute=0),  # Monday 06:00
        'options': {
            "queue": 'activity'
        }
    },
    
    # Monitoring
    'health-check': {
        'task': 'api.tasks.activity.health_check_activity_system',
        'schedule': crontab(minute='*/15'),  # Every 15 minutes
        'options': {
            "queue": 'activity'
        }
    },
    
    # Metric snapshot
    'create-daily-snapshots': {
        # The name the task registers under (@shared_task(name=...)), not its module path.
        'task': 'evaluation.create_daily_snapshots',
        'schedule': crontab(hour=2, minute=0),  # 2 AM daily
        # The evaluation worker's queue; without one it waits in "celery", which no worker reads.
        'options': {'queue': 'evaluation', 'expires': 3600}  # Task expires after 1 hour
    },

    # Fleet: canary timers run out even when no device calls; health data is kept 7 days.
    'fleet-advance-rollouts': {
        'task': 'activity:fleet_advance_rollouts',
        'schedule': 60.0,
        'options': {'queue': 'activity', 'expires': 55},
    },
    'fleet-prune-health': {
        'task': 'activity:fleet_prune_health',
        'schedule': crontab(hour=3, minute=30),
        'options': {'queue': 'activity'},
    },
    'fleet-prune-samples': {
        'task': 'activity:fleet_prune_samples',
        'schedule': crontab(hour=3, minute=45),
        'options': {'queue': 'activity'},
    },
    # Field drift: each site against its own baseline, from devices' hourly prediction summaries.
    'fleet-check-field': {
        'task': 'activity:fleet_check_field',
        'schedule': crontab(minute=10),
        'options': {'queue': 'activity', 'expires': 3000},
    },

    # Inference jobs: requeue lapsed claims, move jobs no agent picked up to the platform
    'inference-sweep': {
        'task': 'activity:inference_sweep',
        'schedule': 60.0,
        'options': {'queue': 'activity', 'expires': 55},
    },

    # Continuous training loop: evaluate retraining policies every hour
    'evaluate-retraining-policies': {
        'task': 'api.tasks.retraining.evaluate_retraining_policies',
        'schedule': crontab(minute=0),   # Every hour on the hour
        'options': {'queue': 'activity'},
    },
}


class DevelopmentConfig(BaseConfig):
    """Development environment configuration"""
    CELERY_TASK_ALWAYS_EAGER = False  # Set True to run tasks synchronously in dev
    CELERY_TASK_EAGER_PROPAGATES = True


class ProductionConfig(BaseConfig):
    """Production environment configuration"""
    # More conservative settings for production
    CELERY_WORKER_PREFETCH_MULTIPLIER = 4
    CELERY_WORKER_MAX_TASKS_PER_CHILD = 500
    CELERY_WORKER_SEND_TASK_EVENTS = True  # Enable for monitoring
    CELERY_TASK_SEND_SENT_EVENT = True


class TestConfig(BaseConfig):
    """Test environment configuration"""
    CELERY_TASK_ALWAYS_EAGER = True  # Run tasks synchronously in tests
    CELERY_TASK_EAGER_PROPAGATES = True
    CELERY_RESULT_BACKEND = 'cache+memory://'


def get_config():
    """Get configuration based on environment"""
    config_map = {
        'development': DevelopmentConfig,
        'production': ProductionConfig,
        'test': TestConfig,
    }
    return config_map.get(CELERY_ENV, DevelopmentConfig)()


# Export settings
settings = get_config()

