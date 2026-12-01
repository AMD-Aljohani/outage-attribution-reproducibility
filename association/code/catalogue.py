"""Unified upstream catalogue with selection channel and timestamp semantics.

Each record keeps the onset interval stated by its sources. ``channel`` says how the
record entered: ``index`` = provider post-mortem/history index (selected without
reference to downstream episodes), ``legacy`` = retrospective search that partly used
detected episodes. Provider tokens map to the downstream naming lexicon.
"""
import pandas as pd

ROWS = [
    # id, provider tokens, onset_low, onset_high, mechanism, scope, documentation, channel, source
    ("C00", "Cloudflare|AWS", "2025-08-21 16:27", "2025-08-21 16:27", "interconnect congestion", "interconnect", "provider report", "index", "https://blog.cloudflare.com/cloudflare-incident-on-august-21-2025/"),
    ("C01", "Cloudflare", "2025-09-12 17:57", "2025-09-12 17:57", "dashboard/API overload", "control plane", "provider report", "index", "https://blog.cloudflare.com/deep-dive-into-cloudflares-sept-12-dashboard-and-api-outage/"),
    ("C02", "AWS", "2025-10-20 06:48", "2025-10-20 06:48", "DynamoDB DNS race", "region us-east-1", "provider report", "index", "https://aws.amazon.com/message/101925/"),
    ("C03", "Microsoft", "2025-10-29 15:41", "2025-10-29 15:45", "Front Door configuration", "global edge", "provider report (Azure PIR YKYN-BWZ)", "legacy", "https://azure.status.microsoft/en-us/status/history/"),
    ("C04", "Cloudflare", "2025-11-18 11:20", "2025-11-18 11:20", "Bot Management feature file", "global edge", "provider report", "index", "https://blog.cloudflare.com/18-november-2025-outage/"),
    ("C05", "Cloudflare", "2025-12-05 08:47", "2025-12-05 08:47", "configuration change", "global edge", "provider report", "index", "https://blog.cloudflare.com/5-december-2025-outage/"),
    ("C06", "Microsoft", "2026-01-22 18:55", "2026-01-22 18:55", "M365 North America capacity", "regional service", "provider notice MO1221364, public relay", "legacy", "https://groups.google.com/g/a-pl/c/53n5wfcRuhQ"),
    ("C07", "Cloudflare", "2026-02-20 17:48", "2026-02-20 17:56", "BYOIP prefix withdrawal (BGP)", "customer prefixes", "provider report", "index", "https://blog.cloudflare.com/cloudflare-outage-february-20-2026/"),
    ("C08", "AWS", "2026-03-01 12:30", "2026-03-01 12:30", "physical damage mec1-az2", "availability zone", "provider status via press", "legacy", "https://www.meed.com/amazon-data-centre-hit-highlights-sector-vulnerabilities"),
    ("C09", "AWS", "2026-05-07 23:20", "2026-05-07 23:20", "thermal event use1-az4", "availability zone", "provider status via press", "legacy", "https://www.theregister.com/off-prem/2026/05/08/aws-warns-of-ec2-impairment-as-power-loss-hits-notorious-us-east-1-region/5235509"),
    ("C10", "Cloudflare", "2026-06-22 13:35", "2026-06-22 13:35", "third-party fibre cut", "regional network", "provider status", "legacy", "https://www.cloudflarestatus.com/incidents/v3yl7jqmqj51"),
    ("C11", "AWS", "2026-07-16 07:45", "2026-07-16 07:45", "CloudFront VPC Origins config", "global edge feature", "provider status via press", "legacy", "https://blog.incidenthub.cloud/aws-cloudfront-outage-jul-16-2026"),
    ("C12", "Microsoft", "2026-07-23 14:44", "2026-07-23 14:44", "WAN route removal", "region", "provider report (Azure PIR ZJV6-SGG) via press", "legacy", "https://www.networkworld.com/article/4201168/microsoft-explains-why-its-west-us-azure-and-cloud-services-failed.html"),
    ("C13", "AWS", "2026-07-24 10:55", "2026-07-24 10:55", "border routing", "region us-west-2", "provider status via press", "legacy", "https://blog.incidenthub.cloud/aws-us-west-2-outage-jul-24-2026"),
    ("C14", "Google", "2026-08-20 15:00", "2026-08-20 15:40", "network congestion us-west1", "region", "provider report", "index", "https://status.cloud.google.com/incidents/utF3FMFdQfwBzJcGG6vf"),
    ("C15", "Google", "2026-09-01 14:41", "2026-09-01 14:42", "fabric isolation us-central1-b", "zone", "provider report", "index", "https://status.cloud.google.com/incidents/J5ia5t9p3g9Q5Wi7r8Ev"),
    ("C16", "Salesforce", "2026-09-16 07:50", "2026-09-16 07:50", "login service exhaustion", "global", "provider status via press", "legacy", "https://cxtoday.com/salesforce-outage-chaos-the-week-uptime-lost-its-impact"),
    ("C17", "Cloudflare", "2026-01-07 23:48", "2026-01-08 18:19", "DNS record ordering (rollout to declaration)", "resolver", "provider report", "index", "https://blog.cloudflare.com/cname-a-record-order-dns-standards/"),
    ("C18", "Cloudflare", "2026-01-22 20:25", "2026-01-22 20:25", "Miami route leak (BGP)", "regional routing", "provider report", "index", "https://blog.cloudflare.com/route-leak-incident-january-22-2026/"),
    ("C19", "Google", "2026-06-05 07:00", "2026-06-05 07:00", "connectivity incident", "product", "provider history", "index", "https://status.cloud.google.com/incidents/5fGQt4VbkDnr3Yp8PXPr"),
]
COLUMNS = ["id", "providers", "onset_low", "onset_high", "mechanism", "scope", "documentation", "channel", "source"]


def load():
    df = pd.DataFrame(ROWS, columns=COLUMNS)
    for c in ("onset_low", "onset_high"):
        df[c] = pd.to_datetime(df[c], utc=True)
    df["semantics_spread_min"] = (df.onset_high - df.onset_low).dt.total_seconds() / 60
    return df


if __name__ == "__main__":
    import sys
    load().to_csv(sys.argv[1], index=False)
