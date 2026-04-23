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
from scapy.all import *
import datetime
import requests
import pydeck as pdk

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
            <a class="navbar-brand" href="#">SafeNet Defender : Intrusion Detection & Prevention System</a>
            <ul class="navbar-nav">
                <li class="nav-item">
                    <a class="nav-link" href="#upload">Upload CSV</a>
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
            <p>Developed by KESHAV, KUNAL AND KAUSHAL for MAJOR PROJECT 2025</p>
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
    if attack_type == "DDoS Attack":
        # Detect top N frequent destination IPs — but not just frequency, use a smarter threshold
        dest_ip_counts = df['Destination'].value_counts()
        frequent_ips = dest_ip_counts[dest_ip_counts > 100].index  # Example threshold
        anomalies = df[df["Destination"].isin(frequent_ips)]

    elif attack_type == "Man In The Middle attack":
        # For example, maybe you're checking for same IP being both source and destination
        anomalies = df[df["Source"] == df["Destination"]]

    elif attack_type == "Nmap Scan":
        # Maybe you're using port scan behavior or packet flags
        anomalies = df[df['Protocol'] == 'TCP']  # placeholder condition, adapt to your logic

    else:
        anomalies = pd.DataFrame()  # No anomalies
    # Add threat severity score
    anomalies["Threat_Severity_Score"] = anomalies.apply(lambda row: compute_severity(row, attack_type), axis=1)

    return anomalies

def remove_anomalous_packets(original_df, anomalies):
    if anomalies is None or len(anomalies) == 0:
        return original_df  # No anomalies to remove
    clean_df = original_df.drop(anomalies.index)
    return clean_df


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
    st.write(f"### Intrusion Detection Results for {attack_type}")

    if len(anomalies) > 0:
        st.warning(
            f"Intrusion detected in the file for {attack_type}: {len(anomalies)} occurrences"
        )

        # Display first few rows of anomalies
        st.write("### Sample Intrusion Detected:")
        st.write(anomalies.head(10))

        # Plotting anomalies over time
        st.write("### Timeline of Intrusion")
        if "Time" in anomalies.columns:
            plt.figure(figsize=(10, 6))
            plt.scatter(
                anomalies["Time"],
                [1] * len(anomalies),
                color="red",
                label=attack_type,
                marker="o",
            )
            plt.title(f"Intrusion Timeline for {attack_type}")
            plt.xlabel("Time (seconds)")
            plt.ylabel("Intrusion")
            plt.grid(True)
            plt.legend()
            st.pyplot(plt)

        # Show histogram of anomalies
        st.write("### Distribution of Intrusion Over Time")
        if "Time" in anomalies.columns:
            plt.figure(figsize=(12, 6))
            plt.hist(anomalies["Time"], bins=50, color="skyblue", edgecolor="black")
            plt.title(f"Histogram of {attack_type} Intrusion Over Time")
            plt.xlabel("Time (seconds)")
            plt.ylabel("Frequency")
            plt.grid(True)
            st.pyplot(plt)

    else:
        st.success("No Intrusion detected in the uploaded file.")

# def remove_anomalous_packets(input_csv_path, output_csv_path, anomaly_column='Label', anomaly_values=['anomaly', 'attack', 1]):
#     """
#     Reads the input CSV, removes rows with anomalies based on the column and values provided,
#     and saves the cleaned file.
#     """
#     df = pd.read_csv(input_csv_path)

#     # Check the column and remove anomalies
#     if anomaly_column in df.columns:
#         clean_df = df[~df[anomaly_column].isin(anomaly_values)]
#         clean_df.to_csv(output_csv_path, index=False)
#         print(f"Anomalies removed. Clean file saved to: {output_csv_path}")
#     else:
#         print(f"Anomaly column '{anomaly_column}' not found in the CSV.")

# # Example usage
# remove_anomalous_packets(
#     input_csv_path=r"E:\MAJOR 2\SafeNet Defender - Intrusion Detection and Prevention System\Anamoly Detection\updated_file_with_status.csv",
#     output_csv_path=r"E:\MAJOR 2\SafeNet Defender - Intrusion Detection and Prevention System\Anamoly Detection\clean_traffic.csv",
#     anomaly_column="Label",  # Change as per your column name
#     anomaly_values=["anomaly", "attack", 1]  # Adjust values based on what your dataset uses
# )


# def csv_to_pcap(csv_file, output_pcap):
#     df = pd.read_csv(csv_file)
#     packets = []

#     for _, row in df.iterrows():
#         # Example for TCP packets
#         pkt = IP(src=row['Source'], dst=row['Destination'])/TCP(sport=row['SrcPort'], dport=row['DstPort'])/Raw(load="Safe packet")
#         packets.append(pkt)

#     wrpcap(output_pcap, packets)
#     print(f"Saved cleaned packets to: {output_pcap}")

# csv_to_pcap("clean_traffic.csv", "clean_traffic.pcap")

# if st.button("Clean Traffic File"):
#     remove_anomalous_packets("packets.csv", "clean_packets.csv")
#     st.success("Anomalous packets removed!")

def get_ip_location(ip):
    try:
        response = requests.get(f"http://ip-api.com/json/{ip}").json()
        if response["status"] == "success":
            return {
                "ip": ip,
                "country": response.get("country", ""),
                "city": response.get("city", ""),
                "lat": response.get("lat", None),
                "lon": response.get("lon", None)
            }
    except:
        pass
    return {"ip": ip, "country": "Unknown", "city": "", "lat": None, "lon": None}

def compute_severity(row, attack_type):
    severity = 1  # Base score

    # Example logic (you can expand this based on more features)
    if attack_type == "DDoS Attack":
        if row.get("Length", 0) > 1000:
            severity += 3
        if row.get("Protocol", "") == "UDP":
            severity += 2
        severity += min(row.get("Packets", 0) // 100, 4)  # Simulated high traffic

    elif attack_type == "Man In The Middle attack":
        if row.get("Protocol", "") in ["ARP", "ICMP"]:
            severity += 3
        if "Spoof" in str(row):
            severity += 3

    elif attack_type == "Nmap Scan":
        if "SYN" in str(row) or row.get("Flags", "") == "S":
            severity += 3
        if row.get("Length", 0) < 200:
            severity += 1

    return min(severity, 10)  # cap the score at 10


# Main App
def main():
    # Navbar
    navbar()
    st.title("Intrusion Detection in Uploaded CSV Files")
    st.write("## Upload your CSV file below:")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    anomalies = pd.DataFrame()

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("### Data Preview:")
        st.write(df.head())

        attack_type = st.selectbox(
            "Select the attack type to detect:",
            ["DDoS Attack", "Man In The Middle attack", "Nmap Scan"]
        )

        anomalies = detect_anomalies(df, attack_type)
        display_anomaly_analysis(anomalies, attack_type)
        
        if not anomalies.empty and "Source" in anomalies.columns:
            st.subheader("🌍 Attacker GeoIP Map")

            # Get unique source IPs from anomalies
            unique_ips = anomalies["Source"].unique()
            geo_data = [get_ip_location(ip) for ip in unique_ips]
            geo_df = pd.DataFrame(geo_data)

            # Drop entries where location could not be found
            geo_df = geo_df.dropna(subset=["lat", "lon"])

            if not geo_df.empty:
                st.map(geo_df[["lat", "lon"]])  # Show locations on map
                st.dataframe(geo_df)  # Optionally show full location details
            else:
                st.info("No valid IP location data found.")

        if len(anomalies) > 0:
            with st.expander("📜 View Log Details"):
                st.markdown("### 🧾 Anomaly Detection Log")
                st.write(f"**Filename:** `{uploaded_file.name}`")
                st.write(f"**Uploaded on:** `{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`")
                st.write(f"**Attack Type Detected:** `{attack_type}`")
                st.write(f"**Total Anomalies Found:** `{len(anomalies)}`")

                if attack_type == "DDoS Attack":
                    st.write("**Top Destination IPs involved:**")
                    st.write(anomalies["Destination"].value_counts().head())
                elif attack_type == "Man In The Middle attack" or attack_type == "Nmap Scan":
                    st.write("**Top Source IPs involved:**")
                    st.write(anomalies["Source"].value_counts().head())

                st.write("**Sample Anomalous Entries:**")
                st.dataframe(anomalies.head())
        log_text = f"""Anomaly Detection Log ------------------------- Filename: {uploaded_file.name}
                Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                Attack Type: {attack_type}
                Anomalies Detected: {len(anomalies)}
                Columns in Data: {', '.join(anomalies.columns)}
                """
        if attack_type == "DDoS Attack":
            top_ips = anomalies["Destination"].value_counts().head(5)
            log_text += "📌 Top Destination IPs involved in anomaly:\n"
            for ip, count in top_ips.items():
                log_text += f"   - {ip} → {count} packets\n"

        elif attack_type in ["Man In The Middle attack", "Nmap Scan"]:
            top_ips = anomalies["Source"].value_counts().head(5)
            log_text += "📌 Top Source IPs involved in anomaly:\n"
            for ip, count in top_ips.items():
                log_text += f"   - {ip} → {count} packets\n"

        log_text += "\n🔍 Sample Anomaly Data (first 5 rows):\n"
        log_text += anomalies.head().to_string(index=False)
        log_file = log_text.encode("utf-8")
        st.download_button("📄 Download Log File", log_file, "detection_log.txt", "text/plain")

        if len(anomalies) > 0:
            st.warning(f"⚠️ {len(anomalies)} anomalies detected.")

            if st.button("Remove Anomalies from Dataset"):
                # Logic to remove anomalies
                if attack_type == "DDoS Attack":
                    clean_df = df[~df["Destination"].isin(anomalies["Destination"])]
                elif attack_type == "Man In The Middle attack":
                    clean_df = df.drop(anomalies.index)
                elif attack_type == "Nmap Scan":
                    clean_df = df.drop(anomalies.index)
                else:
                    clean_df = df  # fallback

                st.success("Anomalies removed. Download the clean dataset below 👇")
                clean_csv = clean_df.to_csv(index=False).encode('utf-8')
                st.download_button("Download Clean CSV", clean_csv, "clean_data.csv", "text/csv")

        else:
            st.info("✅ No anomalies detected in the uploaded file.")

    else:
        st.info("Please upload a file to begin.")

    # Footer
    footer()



if __name__ == "__main__":
    main()
