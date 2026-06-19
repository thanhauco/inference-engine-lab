terraform {
  required_version = ">= 1.5"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 4.0"
    }
  }
}

provider "azurerm" {
  features {}
}

# AKS cluster with a CPU system pool plus an optional GPU user pool for the real
# engines (vLLM / SGLang / TensorRT-LLM). The mock engine + gateway run on the CPU
# pool, so you can start cheap and add GPUs only when needed.

resource "azurerm_resource_group" "this" {
  name     = var.resource_group_name
  location = var.location
}

resource "azurerm_kubernetes_cluster" "this" {
  name                = var.cluster_name
  location            = azurerm_resource_group.this.location
  resource_group_name = azurerm_resource_group.this.name
  dns_prefix          = var.cluster_name

  default_node_pool {
    name       = "system"
    node_count = var.system_node_count
    vm_size    = var.system_vm_size
  }

  identity {
    type = "SystemAssigned"
  }

  tags = {
    project = "inference-engine-lab"
  }
}

# GPU node pool — created only when var.enable_gpu_pool = true.
resource "azurerm_kubernetes_cluster_node_pool" "gpu" {
  count                 = var.enable_gpu_pool ? 1 : 0
  name                  = "gpu"
  kubernetes_cluster_id = azurerm_kubernetes_cluster.this.id
  vm_size               = var.gpu_vm_size
  node_count            = var.gpu_node_count

  node_labels = {
    "kubernetes.azure.com/agentpool" = "gpu"
    "workload"                       = "inference"
  }
  node_taints = ["nvidia.com/gpu=present:NoSchedule"]

  tags = {
    project = "inference-engine-lab"
  }
}
