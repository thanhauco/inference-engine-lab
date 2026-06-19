# Terraform — AKS with an optional GPU node pool

Provisions an AKS cluster with a CPU system pool (for the mock engine + gateway) and
an **optional** GPU node pool (for vLLM / SGLang / TensorRT-LLM). Start CPU-only and
flip on GPUs when you need them.

## Usage

```bash
cd terraform
terraform init

# CPU-only (cheap): mock engine + gateway
terraform apply

# add a GPU pool when ready (check quota + regional availability first)
terraform apply -var="enable_gpu_pool=true" -var="gpu_vm_size=Standard_NC24ads_A100_v4"

# wire kubectl to the new cluster
$(terraform output -raw kube_config_command)
```

Then deploy the workloads from [`../k8s`](../k8s).

## Notes

- GPU VM families (NC/ND A100, etc.) require **quota** and are region-limited — verify
  before applying.
- The GPU pool is tainted `nvidia.com/gpu=present:NoSchedule`; the vLLM manifest in
  `../k8s/30-vllm-gpu.yaml` tolerates GPU scheduling via its `nodeSelector`.
- Install the **NVIDIA device plugin** on the cluster so `nvidia.com/gpu` resources are
  schedulable.
- This is a starting-point template, not a hardened landing zone. For networking,
  identity, and observability add-ons, see [`../plan.md`](../plan.md) Phase 8.
