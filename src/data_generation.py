import pandas as pd
import random
from pathlib import Path

random.seed(42)

"""data = [
    # Network Issue
    ("Users at the Accra branch cannot connect to the internet this morning.", "Network Issue"),
    ("The office Wi-Fi keeps disconnecting every few minutes.", "Network Issue"),
    ("VPN connection fails whenever remote staff try to log in.", "Network Issue"),
    ("The router in the Kumasi office is down and all users are offline.", "Network Issue"),
    ("Network latency is very high during video calls.", "Network Issue"),
    ("Staff cannot access shared drives due to a network outage.", "Network Issue"),

    # Security Incident
    ("A user reported a suspicious phishing email requesting login credentials.", "Security Incident"),
    ("Antivirus detected malware on a staff laptop.", "Security Incident"),
    ("There were multiple failed login attempts on the admin account.", "Security Incident"),
    ("An employee clicked a suspicious link in an email.", "Security Incident"),
    ("Firewall logs show unusual traffic from an internal device.", "Security Incident"),
    ("A workstation may have been compromised after downloading an unknown file.", "Security Incident"),

    # Hardware Issue
    ("The CEO's laptop does not power on.", "Hardware Issue"),
    ("A desktop computer in finance is making a loud clicking noise.", "Hardware Issue"),
    ("The printer on the second floor is jammed again.", "Hardware Issue"),
    ("One of the monitors in the NOC is not displaying anything.", "Hardware Issue"),
    ("The keyboard for the reception PC is not working.", "Hardware Issue"),
    ("A user's docking station is no longer detecting external screens.", "Hardware Issue"),

    # Access Request
    ("Please grant the new employee access to Microsoft Teams and Outlook.", "Access Request"),
    ("The intern needs access to the shared HR folder.", "Access Request"),
    ("Kindly create a VPN account for the field engineer.", "Access Request"),
    ("A staff member requires access to the finance reporting dashboard.", "Access Request"),
    ("Please reset my password and unlock my account.", "Access Request"),
    ("The project manager needs access to the customer portal.", "Access Request"),

    # Service Request
    ("Please install Zoom on my laptop.", "Service Request"),
    ("Kindly set up a new laptop for the branch manager.", "Service Request"),
    ("We need Microsoft Office installed on three computers.", "Service Request"),
    ("Please help configure email on my mobile phone.", "Service Request"),
    ("Request to back up files from an old laptop to a new one.", "Service Request"),
    ("Please provision a new mailbox for the sales team.", "Service Request"),

    # Software/Application Issue
    ("The accounting application crashes whenever I open it.", "Software/Application Issue"),
    ("Users cannot log into the ERP system this afternoon.", "Software/Application Issue"),
    ("Microsoft Excel freezes when large files are opened.", "Software/Application Issue"),
    ("The CRM application is returning an unexpected error message.", "Software/Application Issue"),
    ("The payroll software is very slow during processing.", "Software/Application Issue"),
    ("Teams closes immediately after launch on one laptop.", "Software/Application Issue"),
]"""

def generate_network_issues(n: int) -> list[tuple[str, str]]:
    locations = ["Accra branch", "Kumasi office", "Takoradi site", "head office", "Tema branch"]
    users = ["staff", "users", "remote employees", "engineers", "finance team"]
    systems = ["internet", "VPN", "Wi-Fi", "shared drives", "corporate network"]
    problems = [
        "cannot connect to",
        "are unable to access",
        "keep losing connection to",
        "are experiencing latency on",
        "report intermittent issues with",
    ]
    times = ["this morning", "today", "since yesterday", "this afternoon", "for the past two hours"]

    samples = []
    for _ in range(n):
        text = (
            f"{random.choice(users).capitalize()} at the {random.choice(locations)}"
            f"{random.choice(problems)} the {random.choice(systems)} {random.choice(times)}."
        )
        samples.append((text, "Network Issue"))
    return samples


def generate_security_incidents(n: int) -> list[tuple[str, str]]:
    actors = ["A user", "An employee", "The admin team", "The security analyst", "A staff member"]
    incidents = [
        "reported a suspicious phishing email",
        "detected malware on a laptop",
        "noticed repeated failed login attempts",
        "observed unusual traffic from an internal device",
        "flagged a possible account compromise",
    ]
    impacts = [
        "requesting login credentials",
        "after opening an unknown attachment",
        "targeting the email system",
        "from an unfamiliar IP address",
        "that may require immediate investigation",
    ]

    samples = []

    for _ in range(n):
        text = (
            f"{random.choice(actors)} {random.choice(incidents)}"
            f"{random.choice(impacts)}"
        )
        samples.append((text, "Security Incident"))
    return samples


def generate_hardware_issues(n: int) -> list[tuple[str, str]]:
    devices = ["laptop", "desktop", "printer", "monitor", "keyboard", "docking station"]
    owners = ["CEO's", "finance team's", "reception", "NOC", "branch manager's", "user's"]
    problems = [
        "is not powering on",
        "is making a strange noise",
        "is jammed",
        "is not displaying anything",
        "has stopped working",
        "is not detecting peripherals",
    ]

    samples = []
    for _ in range(n):
        text = (
            f"{random.choice(owners)} {random.choice(devices)}"
            f"{random.choice(problems)}"
        )
        samples.append((text, "Hardware Issue"))
    return samples


def generate_access_requests(n: int) -> list[tuple[str, str]]:
    people = ["new employee", "intern", "field engineer", "project manager", "consultant", "sales lead"]
    requests = [
        "needs access to Microsoft Teams and Outlook",
        "requires access to the shared HR folder",
        "needs a VPN account created",
        "requires access to the customer portal",
        "needs their password reset and account unlocked",
        "requires access to the reporting dashboard",
    ]

    samples = []
    for _ in range(n):
        text = f"Please assist. The {random.choice(people)} {random.choice(requests)}."
        samples.append((text, "Access Request"))
    return samples


def generate_service_requests(n: int) -> list[tuple[str, str]]:
    actions = [
        "install Zoom on my laptop",
        "set up a new laptop for a staff member",
        "install Microsoft Office on three computers",
        "configure email on a mobile phone",
        "migrate files from an old laptop to a new one",
        "provision a new mailbox for the sales team",
    ]
    openers = [
        "Please",
        "Kindly",
        "Can you please",
        "I would like to request that you",
        "Support is requested to",
    ]

    samples = []
    for _ in range(n):
        text = f"{random.choice(openers)} {random.choice(actions)}."
        samples.append((text, "Service Request"))
    return samples


def generate_software_issues(n: int) -> list[tuple[str, str]]:
    apps = ["ERP system", "CRM application", "payroll software", "Microsoft Excel", "Teams", "accounting application"]
    problems = [
        "crashes when opened",
        "is returning an unexpected error",
        "freezes during use",
        "is very slow during processing",
        "closes immediately after launch",
        "fails to load for users",
    ]
    times = ["this morning", "today", "after the latest update", "for one user", "for multiple users"]

    samples = []
    for _ in range(n):
        text = f"The {random.choice(apps)} {random.choice(problems)} {random.choice(times)}."
        samples.append((text, "Software/Application Issue"))
    return samples


def generate_password_reset_requests(n: int) -> list[tuple[str, str]]:
    users = ["user", "staff member", "team lead", "branch officer", "sales executive", "finance officer"]
    reasons = [
        "forgot their password",
        "has been locked out of their account",
        "cannot log in after multiple attempts",
        "needs urgent access restored",
        "is unable to authenticate",
    ]

    samples = []
    for _ in range(n):
        text = f"The {random.choice(users)} {random.choice(reasons)}. Please reset the account."
        samples.append((text, "Access Request"))
    return samples


def build_dataset(samples_per_class: int = 50) -> pd.DataFrame:
    data = []
    data.extend(generate_network_issues(samples_per_class))
    data.extend(generate_security_incidents(samples_per_class))
    data.extend(generate_hardware_issues(samples_per_class))
    data.extend(generate_access_requests(samples_per_class))
    data.extend(generate_service_requests(samples_per_class))
    data.extend(generate_software_issues(samples_per_class))

    # extra access-request variant to improve wording diversity
    data.extend(generate_password_reset_requests(samples_per_class // 2))

    df = pd.DataFrame(data, columns=["ticket_text", "category"])

    # shuffle rows
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def save_dataset(df:pd.DataFrame, filename: str = "synthetic_tickets.csv") -> Path:
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / filename
    df.to_csv(output_path, index=False)
    return output_path


if __name__=="__main__":
    df = build_dataset(samples_per_class=50)
    output_path = save_dataset(df)

    print(f"Dataset saved to: {output_path}")
    print(f"Shape: {df.shape}")
    print("\nClass distribution:")
    print(df["category"].value_counts())
    print("\nSample rows:")
    print(df.head())