<!-- FORK-FILE session-routing -->
# Per-channel model and reasoning selection

Routing is native upstream configuration. There is no private classifier, no
`pre_agent_route` hook and no durable birth-route receipt: the model and reasoning effort
a channel gets are resolved on every turn from the config the channel routes to.

Both mechanisms exist at the build pin `ee5b5ec21e576ccf9b941f9ff71330418415a5cb`.

## Channel or thread to profile

`gateway.profile_routes` binds a platform scope to a profile, most specific first:
platform + `chat_id` + `thread_id`, then platform + `chat_id`, then platform + `guild_id`.
For Discord threads and forum posts `parent_chat_id` carries the direct parent, so a
channel route also matches every thread under it. The routed profile is an independent
island, so its own `model.default`, `model.provider`, `agent.reasoning_effort` and
`agent.reasoning_overrides` decide the request. This needs `gateway.multiplex_profiles`.

```yaml
# Example only. Never installed by this rebuild; no live channel is configured here.
gateway:
  multiplex_profiles: true
  profile_routes:
    - name: research-channel
      platform: discord
      chat_id: "100000000000000001"
      profile: research
    - name: triage-thread
      platform: discord
      chat_id: "100000000000000001"
      thread_id: "100000000000000002"
      profile: triage
```

```yaml
# ~/.hermes/profiles/research/config.yaml — example only.
model:
  default: research-model
  provider: openrouter
agent:
  reasoning_effort: high
```

## Channel to model, inside one profile

`platforms.<name>.channel_overrides` picks a model and provider per channel without a
second profile. Lookup order is `chat_id`, then `thread_id`, then `parent_chat_id`, so a
thread with its own entry keeps it and a thread without one inherits its parent's.

```yaml
# Example only.
platforms:
  discord:
    channel_overrides:
      "100000000000000001":
        model: research-model
        provider: openrouter
      "100000000000000002":
        model: triage-model
        provider: openrouter
agent:
  reasoning_effort: medium
  reasoning_overrides:
    research-model: high
    triage-model: low
```

**Known ceiling.** `ChannelOverride` carries `model`, `provider` and `system_prompt` only.
Reasoning is resolved per *model* (`agent.reasoning_overrides`) or per *profile*
(`agent.reasoning_effort`), never per channel directly. Two channels that share one model
inside one profile therefore share its reasoning effort; give them different profiles via
`profile_routes` when they must differ. No private replacement is added for this.

## Session identity

Delivery may name the parent channel while identity belongs to the thread: a Discord
message whose reply will be auto-threaded keys on the thread it will be delivered into, so
the opening turn and its in-thread follow-ups share one session — and therefore one
selected model — instead of splitting across two.
