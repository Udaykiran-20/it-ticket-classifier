"""Step 1a - Generate a synthetic IT support ticket dataset.
Swap this out for a real dataset (CSV with columns: ticket_id, text, category, priority) if you have one."""
import random
import pandas as pd

random.seed(42)

TEMPLATES = {
    "Network": [
        "unable to connect to {net} from {place}",
        "{net} is very slow since morning in {place}",
        "internet keeps dropping in {place}, {net} disconnects every few minutes",
        "cannot reach the {net}, ping request timed out",
        "{net} not working in {place}, no ip address assigned",
    ],
    "Access & Account": [
        "i forgot my {acc} password and need a reset",
        "my {acc} account is locked after multiple login attempts",
        "need access to the {acc} shared folder for my project",
        "please create a new {acc} account for a new joiner",
        "unable to login to {acc}, it says invalid credentials",
    ],
    "Hardware": [
        "my {hw} is not working properly, it stopped responding",
        "{hw} is making a loud noise and heating up",
        "the {hw} screen is flickering and sometimes goes black",
        "need a replacement {hw}, the current one is damaged",
        "{hw} will not turn on even after charging",
    ],
    "Software": [
        "{sw} keeps crashing when i open it",
        "need {sw} installed on my laptop for the project",
        "{sw} shows an error message and will not start",
        "please update {sw} to the latest version",
        "licence for {sw} has expired, need renewal",
    ],
    "Email": [
        "not receiving emails in {mail}, inbox is empty since morning",
        "unable to send emails from {mail}, they stay in outbox",
        "{mail} mailbox is full, need more storage",
        "calendar invites not syncing in {mail}",
        "my emails are going to spam folder in {mail}",
    ],
    "Security": [
        "received a suspicious phishing email asking for my {acc} password",
        "antivirus detected a malware on my {hw}",
        "i think my {acc} account has been hacked, unknown login seen",
        "lost my {hw}, need to block access to company data",
        "unauthorised access attempt detected on {net}",
    ],
}
FILL = {
    "net": ["vpn", "office wifi", "lan", "company network", "intranet portal"],
    "place": ["the 3rd floor", "conference room", "my desk", "home office", "the new building"],
    "acc": ["windows", "sap", "active directory", "jira", "servicenow", "company portal"],
    "hw": ["laptop", "monitor", "keyboard", "mouse", "docking station", "printer"],
    "sw": ["ms office", "teams", "zoom", "visual studio", "chrome", "vpn client", "sap gui"],
    "mail": ["outlook", "company mail", "webmail"],
}
URGENT = ["urgent", "asap", "critical", "production is down", "entire team affected", "client meeting in 10 minutes"]
CALM = ["when possible", "no rush", "low priority", "whenever you get time", ""]
FILLERS = ["hi team,", "hello,", "dear support,", "good morning,", "please help.", "thanks in advance.", ""]

def priority_for(category, urgent, calm):
    if urgent:
        return random.choices(["Critical", "High"], [0.6, 0.4])[0]
    if calm:
        return random.choices(["Low", "Medium"], [0.8, 0.2])[0]
    base = {"Security": ["High", "Critical", "Medium"], "Network": ["High", "Medium", "Low"],
            "Hardware": ["Medium", "Low", "High"], "Software": ["Medium", "Low", "High"],
            "Email": ["Medium", "Low", "High"], "Access & Account": ["Medium", "Low", "High"]}[category]
    return random.choices(base, [0.6, 0.3, 0.1])[0]

rows = []
n_per_cat = {"Network": 520, "Access & Account": 600, "Hardware": 420, "Software": 520, "Email": 380, "Security": 260}
tid = 1000
for cat, n in n_per_cat.items():
    for _ in range(n):
        t = random.choice(TEMPLATES[cat])
        text = t.format(**{k: random.choice(v) for k, v in FILL.items()})
        urgent = random.random() < 0.18
        calm = (not urgent) and random.random() < 0.2
        extra = random.choice(URGENT) if urgent else (random.choice(CALM) if calm else "")
        text = f"{random.choice(FILLERS)} {text} {extra}".strip()
        if random.random() < 0.25: text = text.upper() if random.random() < 0.3 else text.capitalize()
        if random.random() < 0.15: text += "!!!"
        rows.append([f"INC{tid}", text, cat, priority_for(cat, urgent, calm)])
        tid += 1

df = pd.DataFrame(rows, columns=["ticket_id", "text", "category", "priority"])
# Add real-world mess: duplicates and missing values
df = pd.concat([df, df.sample(60, random_state=1)], ignore_index=True)
df.loc[df.sample(25, random_state=2).index, "text"] = None
df.loc[df.sample(15, random_state=3).index, "priority"] = None
df = df.sample(frac=1, random_state=7).reset_index(drop=True)
df.to_csv("data/raw_tickets.csv", index=False)
print("Raw dataset saved:", df.shape)
print(df.head(8).to_string())
