# Remote AQ Drill pilot

The invite executable contains the HTTPS host address and an invite token. Share it only with friends you intend to give access to the benchmark and its model weights. Keep the host broker and Cloudflare tunnel running. A new temporary hostname requires a new invite executable.

A friend opens AQ Drill Invite.exe and presses Y to consent. It downloads and verifies the runtime, then starts accepting evaluator jobs immediately. Closing its console stops volunteering compute. The pilot uses CUDA on compatible NVIDIA hardware.

From the host workspace, list computers and adjust assignments with these commands.

    python work/distributed-drill/host_control.py work/distributed-drill/group-benchmark list
    python work/distributed-drill/host_control.py work/distributed-drill/group-benchmark limit --worker COMPUTER --threads 8
    python work/distributed-drill/host_control.py work/distributed-drill/group-benchmark pause --worker COMPUTER
    python work/distributed-drill/host_control.py work/distributed-drill/group-benchmark resume --worker COMPUTER
    python work/distributed-drill/pool.py status work/distributed-drill/group-benchmark

The host thread limit takes effect at the next shard. Pause releases the current shard after the next worker heartbeat. Workers default to the machine logical CPU count up to 64 simulator threads unless the host lowers the limit. Equal-size shards are assigned to available workers, so faster PCs finish more shards. Status reports measured per-PC and combined speed. The pilot runs paired simulator evaluations. The existing learner still collects training rollouts and applies PPO locally.

