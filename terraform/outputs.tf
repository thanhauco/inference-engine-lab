output "cluster_name" {
  value       = azurerm_kubernetes_cluster.this.name
  description = "AKS cluster name."
}

output "resource_group" {
  value       = azurerm_resource_group.this.name
  description = "Resource group name."
}

output "kube_config_command" {
  value       = "az aks get-credentials --resource-group ${azurerm_resource_group.this.name} --name ${azurerm_kubernetes_cluster.this.name}"
  description = "Run this to configure kubectl."
}

output "gpu_pool_enabled" {
  value       = var.enable_gpu_pool
  description = "Whether the GPU node pool was created."
}
