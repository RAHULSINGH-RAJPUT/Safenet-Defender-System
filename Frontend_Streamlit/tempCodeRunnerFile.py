import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import ipaddress
import re
import numpy as np


# Custom CSS for styling
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# Apply custom CSS
local_css("styles.css")


# Navbar implementation
def navbar():
    st.markdown(
        """
        <nav class="navbar fixed-top navbar-expand-lg navbar-dark">
            <a class="navbar-brand" href="http://localhost:8501/">Anomaly Detection</a>
            <ul class="navbar-nav">
                <li class="nav-item">
                    <a class="nav-link" href="#upload">Upload CSV</a>
                </li>
                <li class="nav-item">
                    <a class="nav-link" href="#about">About</a>
                </li>
            </ul>
        </nav>
        """,
        unsafe_allow_html=True,
    )


# Footer implementation
def footer():
    st.markdown(
        """
        <footer>
            <p>Developed by KESHAV and KUNAL for MAJOR PROJECT 2024</p>
        </footer>
        """,
        unsafe_allow_html=True,
    )


# Feature extraction for DDoS detection
def feature_extraction(df):
    features = []
    for destination in df["Destination"].unique():
        dest_df = df[df["Destination"] == destination]

        # Extract packet frequency feature
        packet_count = len(dest_df)

        # Unique sources targeting the destination
        unique_sources = dest_df["Source"].nunique()

        # Average packet length to the destination
        avg_length = dest_df["Length"].mean()

        # Capture the earliest timestamp for this destination
        first_time = dest_df["Time"].min() if "Time" in dest_df.columns else 0

        features.append([destination, packet_count, unique_sources, avg_length, first_time])

    # Create a DataFrame with extracted features
    feature_df = pd.DataFrame(
        features,
        columns=["Destination", "Packet_Count", "Unique_Sources", "Avg_Length", "Time"],
    )
    return feature_df



# MITM attack detection functions
def load_and_preprocess_data(df):
    """Load and preprocess the PCAP CSV data."""
    # Extract features from the Info column
    df["Protocol"] = df["Info"].apply(lambda x: x.split()[0])

    # Convert IP addresses to numerical values
    def ip_to_int(ip):
        try:
            return int(ipaddress.ip_address(ip))
        except:
            return 0

    df["Source_IP"] = df["Source"].apply(ip_to_int)
    df["Dest_IP"] = df["Destination"].apply(ip_to_int)

    # Extract port numbers if present
    def extract_port(address):
        port_match = re.search(r":(\d+)$", str(address))
        return int(port_match.group(1)) if port_match else 0

    df["Source_Port"] = df["Source"].apply(extract_port)
    df["Dest_Port"] = df["Destination"].apply(extract_port)

    return df


def label_mitm_attacks(df):
    """Label potential MITM attacks based on various indicators."""
    # Initialize the label column
    df["is_attack"] = 0

    # ARP spoofing detection
    df.loc[df["Protocol"] == "ARP", "is_attack"] = 1

    # DNS spoofing detection (multiple responses with different answers)
    dns_responses = df[df["Info"].str.contains("DNS Response", na=False)]
    suspicious_dns = dns_responses.groupby("Source")["Destination"].nunique()
    suspicious_ips = suspicious_dns[suspicious_dns > 3].index
    df.loc[df["Source"].isin(suspicious_ips), "is_attack"] = 1

    # SSL/TLS version attacks
    df.loc[
        df["Info"].str.contains("SSLv2|SSLv3|TLSv1.0", na=False, regex=True),
        "is_attack",
    ] = 1

    # Unusual packet lengths
    avg_length = df["Length"].mean()
    std_length = df["Length"].std()
    df.loc[df["Length"] > (avg_length + 3 * std_length), "is_attack"] = 1

    return df


def prepare_features(df):
    """Prepare features for model training."""
    le = LabelEncoder()
    df["Protocol_encoded"] = le.fit_transform(df["Protocol"])

    features = [
        "Source_IP",
        "Dest_IP",
        "Source_Port",
        "Dest_Port",
        "Length",
        "Protocol_encoded",
    ]

    X = df[features]
    y = df["is_attack"]

    return X, y


def train_model(X, y):
    """Train a Random Forest model for MITM detection."""
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train the model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train) 

    # Evaluate the model
    y_pred = model.predict(X_test)

    return model, X_test, y_test


def analyze_suspicious_packets(df, model, X):
    """Analyze packets predicted as suspicious."""
    predictions = model.predict(X)
    suspicious_indices = np.where(predictions == 1)[0]

    suspicious_packets = df.iloc[suspicious_indices]
    return suspicious_packets


# Function to detect anomalies in the uploaded CSV file
def detect_anomalies(df, attack_type):
    anomalies = pd.DataFrame()
    if attack_type == "DDoS Attack":
        # Extract features for DDoS detection
        feature_df = feature_extraction(df)
        isolation_forest = IsolationForest(contamination=0.05)
        feature_df["Anomaly"] = isolation_forest.fit_predict(
            feature_df[["Packet_Count", "Unique_Sources", "Avg_Length"]]
        )
        feature_df["Anomaly_Label"] = feature_df["Anomaly"].apply(
            lambda x: "DDoS" if x == -1 else "Normal"
        )
        anomalies = feature_df[feature_df["Anomaly_Label"] == "DDoS"]
    elif attack_type == "Man In The Middle attack":
        df = load_and_preprocess_data(df)
        df = label_mitm_attacks(df)
        X, y = prepare_features(df)
        model, X_test, y_test = train_model(X, y)
        anomalies = analyze_suspicious_packets(df, model, X_test)
    elif attack_type == "Nmap Scan":
        # anomalies = df[
        #     df["Info"].str.contains("SYN|FIN|NULL|XMAS|Echo", case=False, na=False)
        # ]
        df["Anomaly_Label"] = df.apply(label_packets, axis=1)
        anomalies = df[df["Anomaly_Label"] == "Nmap Scan Attack"]
    return anomalies


def label_packets(row):
    # Nmap scan indicators
    if row['Protocol'] == 'TCP' and 'SYN' in row['Info']:  # SYN scan
        return 'Nmap Scan Attack'
    elif row['Protocol'] == 'ICMP' and 'Echo' in row['Info']:  # ICMP Ping Sweep
        return 'Nmap Scan Attack'
    elif row['Length'] < 60:  # Small packets often used in scanning
        return 'Nmap Scan Attack'
    else:
        return 'Normal'


# Function to display anomaly analysis and graphs
def display_anomaly_analysis(anomalies, attack_type):
    st.write(f"### Anomaly Detection Results for {attack_type}")

    if len(anomalies) > 0:
        st.warning(
            f"Anomalies detected in the file for {attack_type}: {len(anomalies)} occurrences"
        )

        # Display first few rows of anomalies
        st.write("### Sample Anomalies Detected:")
        st.write(anomalies.head(10))

        # Plotting anomalies over time
        st.write("### Timeline of Anomalies")
        if "Time" in anomalies.columns:
            plt.figure(figsize=(10, 6))
            plt.scatter(
                anomalies["Time"],
                [1] * len(anomalies),
                color="red",
                label=attack_type,
                marker="o",
            )
            plt.title(f"Anomaly Timeline for {attack_type}")
            plt.xlabel("Time (seconds)")
            plt.ylabel("Anomaly")
            plt.grid(True)
            plt.legend()
            st.pyplot(plt)

        # Show histogram of anomalies
        st.write("### Distribution of Anomalies Over Time")
        if "Time" in anomalies.columns:
            plt.figure(figsize=(12, 6))
            plt.hist(anomalies["Time"], bins=50, color="skyblue", edgecolor="black")
            plt.title(f"Histogram of {attack_type} Anomalies Over Time")
            plt.xlabel("Time (seconds)")
            plt.ylabel("Frequency")
            plt.grid(True)
            st.pyplot(plt)

    else:
        st.success("No anomalies detected in the uploaded file.")

# Main App
def main():
    # Initialize Isolation Forest for DDoS detection

    # Navbar
    navbar()
    st.title("Anomaly Detection in Uploaded CSV Files")
    st.write("## Upload your CSV file below:")

    # File upload
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        # Load the dataset
        df = pd.read_csv(uploaded_file)
        st.write("### Data Preview:")
        st.write(df.head())

        attack_type = st.selectbox(
            "Select the attack type to detect:",
            ["DDoS Attack", "Man In The Middle attack", "Nmap Scan"],
        )

        # Perform anomaly detection
        anomalies = detect_anomalies(df, attack_type)

        # Display results
        display_anomaly_analysis(anomalies, attack_type)

    # Footer
    \
        footer()


if __name__ == "__main__":
    main()
