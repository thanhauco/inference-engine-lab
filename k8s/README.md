# Kubernetes

Manifests to run the lab on a cluster. The core (mock engine + gateway) needs **no
GPU**; the vLLM manifest targets a GPU node pool (provision one with the Terraform in
[`../terraform`](../terraform)).

## Apply the core (no GPU)

```bash
kubectl apply -f k8s/00-namespace.yaml
kubectl apply -f k8s/10-mock-engine.yaml
kubectl apply -f k8s/20-gateway.yaml
kubectl get svc -n inference-lab gateway   # external IP for the OpenAI API
```

Build and push the images first (replace `your-org`):

```bash
docker build -t ghcr.io/your-org/inference-lab-mock:latest engines/mock
docker build -t ghcr.io/your-org/inference-lab-gateway:latest gateways/openai-compatible
docker push ghcr.io/your-org/inference-lab-mock:latest
docker push ghcr.io/your-org/inference-lab-gateway:latest
```

## Add a GPU engine

```bash
kubectl create secret generic hf-token -n inference-lab --from-literal=token=$HUGGING_FACE_HUB_TOKEN
kubectl apply -f k8s/30-vllm-gpu.yaml
# then point the gateway at it by updating ENGINES in 20-gateway.yaml
```

Requires the NVIDIA device plugin and a GPU node pool labeled to match the manifest's
`nodeSelector`.

## Notes

- These are starting-point manifests, not a hardened production setup. For Helm,
  autoscaling (HPA/KEDA), and ingress, see [`../plan.md`](../plan.md) Phase 8.
- Prometheus/Grafana can be added via the kube-prometheus-stack Helm chart; the pod
  annotations here (`prometheus.io/scrape`) support annotation-based scraping.
