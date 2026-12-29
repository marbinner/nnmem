"""Replay the failed symmetry check with two expressions for the same logistic loss."""

from itertools import product


from .shrinking import save


def replay(precision, form, seed=10015, steps=480):
    import torch
    from torch.nn import functional as fn
    from .sign_vision import get_images, model, prepare

    torch.set_num_threads(1)
    x, y = get_images(seed, "cifar", 256, "confirm", "bce")
    dtype = getattr(torch, precision)
    pairs = []
    for transform in ("original", "random"):
        a, b = prepare(x, y, seed, transform, "raw", "joint")
        torch.manual_seed(71000 + seed)
        net = model("tanh_1_no", x.shape[1:], 1, 128).to(dtype=dtype)
        opt = torch.optim.SGD(net.parameters(), lr=0.02, momentum=0.9)
        pairs.append((torch.tensor(a, dtype=dtype), torch.tensor(b, dtype=dtype), net, opt))
    gen = torch.Generator().manual_seed(72000 + seed)

    def loss(z, labels):
        if form == "bce":
            return fn.binary_cross_entropy_with_logits(z, labels * 0.5 + 0.5)
        if form == "margin":
            # log(1+exp(-yz)) in log-sum-exp form, without a threshold approximation
            return torch.logaddexp(torch.zeros_like(z), -z * labels).mean()
        raise ValueError(form)

    def gap(a, b, grad=False):
        return max(
            float(torch.max(torch.abs((x.grad - y.grad) if grad else (x - y))))
            for x, y in zip(a.parameters(), b.parameters(), strict=True)
        )

    order = iter(())
    net1, net2 = (pair[2] for pair in pairs)
    for step in range(steps + 1):
        if step % 4 == 0:
            order = iter(torch.randperm(256, generator=gen).split(64))
        if step % 4 == 0 or step <= 4:
            with torch.no_grad():
                predictions = []
                fields = dict()
                for tag, (a, b, net, opt) in zip(("original", "signed"), pairs, strict=True):
                    net.eval()
                    z = net(a).flatten()
                    predictions.append(z * b)
                    fields[tag + "_loss"] = loss(z, b).item()
                    fields[tag + "_accuracy"] = float((z * b > 0).sum()) / len(x)
                yield dict(
                    seed=seed,
                    precision=precision,
                    loss_form=form,
                    step=step,
                    max_margin_difference=float(
                        torch.max(torch.abs(predictions[0] - predictions[1]))
                    ),
                    max_gradient_difference=gap(net1, net2, True) if step else 0.0,
                    max_weight_difference=gap(net1, net2),
                    **fields,
                )
        if step == steps:
            break
        idx = next(order)
        for a, b, net, opt in pairs:
            net.train()
            opt.zero_grad(set_to_none=True)
            loss(net(a[idx]).flatten(), b[idx]).backward()
            opt.step()


def panel():
    for precision, form in product(("float32", "float64"), ("bce", "margin")):
        yield from replay(precision, form)


if __name__ == "__main__":
    save(list(panel()), "odd_replay.csv")
