"""Train the Mixer with optax (one jitted step; data loading left out)."""

import jax
import jax.numpy as jnp
import optax

from model import Mixer


def create(rng):
    model = Mixer(num_classes=10, dim=128, depth=4)
    params = model.init(rng, jnp.zeros((1, 32, 32, 3)))["params"]
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=1e-3, warmup_steps=500, decay_steps=20000, end_value=1e-5
    )
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=schedule, weight_decay=0.05),  # BUG: NORM_WEIGHT_DECAY
    )
    return model, params, tx, tx.init(params)


def train_step(model, tx, params, opt_state, batch, rng):
    def loss_fn(p):
        logits = model.apply({"params": p}, batch["image"], train=True, rngs={"dropout": rng})
        return optax.softmax_cross_entropy_with_integer_labels(logits, batch["label"]).mean()

    loss, grads = jax.value_and_grad(loss_fn)(params)
    updates, opt_state = tx.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state, loss


if __name__ == "__main__":
    model, params, tx, opt_state = create(jax.random.PRNGKey(0))
    print(sum(x.size for x in jax.tree_util.tree_leaves(params)), "parameters")
