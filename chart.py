"""Self-contained figure for the repository README."""


def draw(metrics):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 956 390" role="img" aria-labelledby="title desc">',
             '<title id="title">Low ratings found per 100 orders reviewed</title>',
             '<desc id="desc">Outcomes from two simulated test groups, with random, order channel and model selection.</desc>',
             '<rect width="956" height="390" fill="#f4f8f9"/>',
             '<g font-family="Arial,sans-serif" fill="#18354b">',
             '<text x="28" y="42" font-weight="bold" font-size="24">Low ratings found per 100 orders reviewed</text>',
             '<text x="28" y="71" font-size="16">Simulated orders  /  July–December 2025  /  Review capacity of 10% within each group</text>']
    for x, key, label in [(28, "future", "Later orders"), (500, "unseen", "Customers held out entirely")]:
        d = metrics[key]
        parts.append(f'<text x="{x}" y="121" font-size="19" font-weight="bold">{label}</text>')
        series = [("Random", d["prevalence"], "#748998"),
                  ("Channel only", d["channel_only"]["precision"], "#385f95"),
                  ("Model", d["precision"], "#00766a")]
        for i, (name, value, color) in enumerate(series):
            y = 153 + i * 46
            parts.extend([f'<text x="{x}" y="{y+16}" font-size="16">{name}</text>',
                          f'<rect x="{x+111}" y="{y}" height="22" width="{value*538:.2f}" fill="{color}"/>',
                          f'<text x="{x+416}" y="{y+17}" text-anchor="end" font-weight="bold" font-size="17">{value*100:.1f}</text>'])
        parts.append(f'<text x="{x}" y="305" font-size="16">Model found {d["hits"]:,} in {d["selected"]:,} reviewed orders</text>')
    parts.append('<path d="M28 332H928" stroke="#bfd0d7"/>')
    parts.append('<text x="28" y="362" font-size="15">A low rating is 1–3 out of 5. Random review shows the expected yield at each group’s observed rate.</text></g></svg>')
    return "\n".join(parts) + "\n"
