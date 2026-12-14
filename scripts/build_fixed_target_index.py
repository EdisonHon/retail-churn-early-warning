"""Write the paired sample index and cohort audit for fixed inactivity targets."""

from retail_churn.features.framing import run_framing_analysis

if __name__ == "__main__":
    for key, value in run_framing_analysis().items():
        print(f"{key}: {value}")

