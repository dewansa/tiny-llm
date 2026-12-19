# Compute ledger

One RunPod Secure Cloud H100 80GB HBM3, 100 GB ephemeral container disk, no persistent volume or endpoint. GraphQL quoted high availability and $4.39/hour for secure capacity. The GraphQL deployment request was unauthorized and created no instance. The v2 API confirmed $4.39/hour.

On 19 December 2026 UTC the provider recorded startup at 08:07:46 and deletion returned successfully at 08:40:16. The entire 1,950 seconds includes startup, idle time, downloads and inference. Estimated compute $2.378 plus about $0.008 for storage at $0.10/GB/month over 720 hours. **Estimated total $2.39**, conservatively allow $3 of the $100 cap. The billing endpoint had not posted an itemized charge at the time of checking. No other paid service was provisioned.

Provider stopAt was set to 10:37:45 UTC with a separate workspace deletion timer one minute earlier. After verifying all files we deleted the pod manually through the API. The project pod was absent from the v2 list and GraphQL returned null. The backup timer and mirror were then stopped. **No project resources remain running.**
