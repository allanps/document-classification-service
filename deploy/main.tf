# Trellis demo deployment on Google Cloud.
#
# Single Cloud Run service: FastAPI API + baked model artifact + optional static frontend.
# Secrets (JWT signing key and demo password) live in Secret Manager.

terraform {
  required_version = ">= 1.5"
  required_providers {
    google = { source = "hashicorp/google", version = "~> 5.0" }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_project_service" "apis" {
  for_each = toset([
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "artifactregistry.googleapis.com",
  ])
  service            = each.value
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "trellis" {
  location      = var.region
  repository_id = "trellis"
  format        = "DOCKER"
  description   = "Trellis document classification images"
  depends_on    = [google_project_service.apis]
}

resource "google_service_account" "trellis" {
  account_id   = "trellis-runtime"
  display_name = "Trellis Cloud Run runtime"
}

resource "google_project_iam_member" "secret_accessor" {
  project = var.project_id
  role    = "roles/secretmanager.secretAccessor"
  member  = "serviceAccount:${google_service_account.trellis.email}"
}

resource "google_secret_manager_secret" "jwt_secret" {
  secret_id = "trellis-jwt-secret"
  replication {
    auto {}
  }
}

resource "google_secret_manager_secret_version" "jwt_secret" {
  secret      = google_secret_manager_secret.jwt_secret.id
  secret_data = var.jwt_secret
}

resource "google_secret_manager_secret" "demo_password" {
  secret_id = "trellis-demo-password"
  replication {
    auto {}
  }
}

resource "google_secret_manager_secret_version" "demo_password" {
  secret      = google_secret_manager_secret.demo_password.id
  secret_data = var.demo_password
}

resource "google_cloud_run_v2_service" "api" {
  name     = "trellis-api"
  location = var.region
  depends_on = [
    google_secret_manager_secret_version.jwt_secret,
    google_secret_manager_secret_version.demo_password,
  ]

  template {
    service_account = google_service_account.trellis.email
    containers {
      image = var.image
      ports {
        container_port = 8000
      }
      env {
        name  = "CLASSIFIER_AUTH_ENABLED"
        value = "true"
      }
      env {
        name  = "CLASSIFIER_SERVE_FRONTEND"
        value = "true"
      }
      env {
        name  = "CLASSIFIER_DEMO_USERNAME"
        value = var.demo_username
      }
      env {
        name = "CLASSIFIER_JWT_SECRET"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.jwt_secret.secret_id
            version = "latest"
          }
        }
      }
      env {
        name = "CLASSIFIER_DEMO_PASSWORD"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.demo_password.secret_id
            version = "latest"
          }
        }
      }
      resources {
        limits = {
          cpu    = var.cpu
          memory = var.memory
        }
      }
    }
    scaling {
      min_instance_count = 0
      max_instance_count = var.max_instances
    }
  }
}

resource "google_cloud_run_v2_service_iam_member" "public" {
  name     = google_cloud_run_v2_service.api.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "allUsers"
}

output "service_url" {
  value       = google_cloud_run_v2_service.api.uri
  description = "Public URL for the Trellis demo (UI at /, API at /v1/*)."
}

output "artifact_registry" {
  value = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.trellis.repository_id}"
}
