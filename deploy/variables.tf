variable "project_id" {
  type        = string
  description = "GCP project id."
}

variable "region" {
  type    = string
  default = "us-central1"
}

variable "image" {
  type        = string
  description = "Fully-qualified container image (e.g. us-central1-docker.pkg.dev/PROJECT/trellis/trellis:TAG)."
}

variable "jwt_secret" {
  type        = string
  sensitive   = true
  description = "HS256 signing key. Pass via TF_VAR_jwt_secret; never commit."
}

variable "demo_password" {
  type        = string
  sensitive   = true
  description = "Demo login password. Pass via TF_VAR_demo_password; never commit."
}

variable "demo_username" {
  type    = string
  default = "demo"
}

variable "cpu" {
  type    = string
  default = "1"
}

variable "memory" {
  type    = string
  default = "512Mi"
}

variable "max_instances" {
  type    = number
  default = 3
}
