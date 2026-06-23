variable "resource_group_name" {
  type        = string
  default     = "inference-engine-lab-rg"
  description = "Resource group for the lab."
}

variable "location" {
  type        = string
  default     = "eastus"
  description = "Azure region."
}

variable "cluster_name" {
  type        = string
  default     = "inference-lab-aks"
  description = "AKS cluster name."
}

variable "system_node_count" {
  type        = number
  default     = 2
  description = "Node count for the CPU system pool (runs mock engine + gateway)."
}

variable "system_vm_size" {
  type        = string
  default     = "Standard_D4s_v5"
  description = "VM size for the CPU system pool."
}

variable "enable_gpu_pool" {
  type        = bool
  default     = false
  description = "Create a GPU node pool for vLLM/SGLang/TensorRT-LLM."
}

variable "gpu_vm_size" {
  type        = string
  default     = "Standard_NC24ads_A100_v4"
  description = "GPU VM size (e.g. A100). Check regional availability and quota."
}

variable "gpu_node_count" {
  type        = number
  default     = 1
  description = "Number of GPU nodes."
}
