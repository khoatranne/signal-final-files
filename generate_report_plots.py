import numpy as np
import matplotlib.pyplot as plt
import json
import os

def generate_plots():
    print("Generating plots for the report...")
    
    # ---------------------------------------------------------
    # 1 & 2. PPG and FFT (Remains Synthetic unless C++ updated)
    # ---------------------------------------------------------
    # Since main.cpp only transmits final BPM and not the 800 raw samples, 
    # we use synthetic data for the waveform visualization.
    fs = 100 
    t = np.linspace(0, 8, 800) 
    bpm = 72
    freq = bpm / 60.0
    ppg = np.sin(2 * np.pi * freq * t) + 0.4 * np.sin(2 * np.pi * 2 * freq * t + np.pi/4)
    drift = 1.2 * np.sin(2 * np.pi * 0.15 * t)
    np.random.seed(42)
    noise = 0.15 * np.random.randn(len(t))
    signal = ppg + drift + noise

    plt.figure(figsize=(10, 4))
    plt.plot(t, signal, color='#e63946', linewidth=1.8)
    plt.title('Live PPG Waveform (Synthetic Proxy)', fontsize=14, fontweight='bold')
    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('Normalized Amplitude', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('live_ppg.png', dpi=300)
    plt.close()
    print("-> Created live_ppg.png (Synthetic)")

    signal_zero_mean = signal - np.mean(signal)
    fft_vals = np.fft.rfft(signal_zero_mean)
    fft_freqs = np.fft.rfftfreq(len(t), 1/fs)
    fft_mag = np.abs(fft_vals)

    plt.figure(figsize=(10, 4))
    plt.plot(fft_freqs, fft_mag, color='#1d3557', linewidth=1.8)
    plt.xlim(0, 5) 
    plt.title('Fast Fourier Transform (FFT) of PPG Signal', fontsize=14, fontweight='bold')
    plt.xlabel('Frequency (Hz)', fontsize=12)
    plt.ylabel('Magnitude', fontsize=12)
    peak_idx = np.argmax(fft_mag)
    peak_freq = fft_freqs[peak_idx]
    plt.axvline(x=peak_freq, color='#e63946', linestyle='--', linewidth=2, 
                label=f'Peak Frequency: {peak_freq:.2f} Hz (~{int(peak_freq * 60)} BPM)')
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('fft_plot.png', dpi=300)
    plt.close()
    print("-> Created fft_plot.png (Synthetic)")

    # ---------------------------------------------------------
    # 3. Synthetic Wi-Fi Scan Output (Bar Chart proxy)
    # ---------------------------------------------------------
    networks = ['Fulbright-Student', 'Fulbright-Guest', 'FUV-IoT', 'eduroam', 'MyiPhone-Hotspot']
    rssi_mock = [-45, -55, -60, -68, -82]
    plt.figure(figsize=(8, 5))
    bars = plt.barh(networks, rssi_mock, color='#457b9d', edgecolor='black')
    plt.title('Environmental Context: Wi-Fi Density & RSSI (Synthetic)', fontsize=14, fontweight='bold')
    plt.xlabel('Signal Strength (dBm)', fontsize=12)
    plt.ylabel('Detected SSID', fontsize=12)
    plt.xlim(-100, 0)
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    for bar in bars:
        width = bar.get_width()
        plt.text(width - 2, bar.get_y() + bar.get_height()/2, 
                 f'{width} dBm', va='center', ha='right', color='white', fontweight='bold')
    plt.tight_layout()
    plt.savefig('wifi_scan.png', dpi=300)
    plt.close()
    print("-> Created wifi_scan.png (Synthetic)")

    # ---------------------------------------------------------
    # 4. Sensor Log (Real BPM & Wi-Fi tracking from JSON log)
    # ---------------------------------------------------------
    if os.path.exists('sensor_log.jsonl'):
        bpms = []
        wifi_counts = []
        rssis = []
        with open('sensor_log.jsonl', 'r') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    if 'bpm' in data and data['bpm'] > 0:
                        bpms.append(data['bpm'])
                        wifi_counts.append(data.get('wifi', 0))
                        rssis.append(data.get('rssi', 0))
                except:
                    pass
        
        if len(bpms) > 0:
            plt.figure(figsize=(10, 4))
            plt.plot(bpms, color='#457b9d', linewidth=2, marker='o', markersize=4)
            plt.title('Real-time BPM Tracking (From Sensor Log)', fontsize=14, fontweight='bold')
            plt.xlabel('Time (Readings)', fontsize=12)
            plt.ylabel('Heart Rate (BPM)', fontsize=12)
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            plt.savefig('real_bpm_tracking.png', dpi=300)
            plt.close()
            print("-> Created real_bpm_tracking.png from real logs!")

        if len(wifi_counts) > 0:
            fig, ax1 = plt.subplots(figsize=(10, 4))
            color = '#457b9d'
            ax1.set_xlabel('Time (Readings)', fontsize=12)
            ax1.set_ylabel('Detected Wi-Fi Networks', color=color, fontsize=12)
            ax1.plot(wifi_counts, color=color, linewidth=2, marker='s', markersize=4)
            ax1.tick_params(axis='y', labelcolor=color)
            
            ax2 = ax1.twinx()  
            color = '#e63946'
            ax2.set_ylabel('Average RSSI (dBm)', color=color, fontsize=12)  
            ax2.plot(rssis, color=color, linewidth=2, marker='^', markersize=4, linestyle='--')
            ax2.tick_params(axis='y', labelcolor=color)
            
            plt.title('Real-time Environmental Context (From Sensor Log)', fontsize=14, fontweight='bold')
            fig.tight_layout()
            plt.grid(True, linestyle='--', alpha=0.3)
            plt.savefig('real_wifi_tracking.png', dpi=300)
            plt.close()
            print("-> Created real_wifi_tracking.png from real logs!")
    else:
        print("-> sensor_log.jsonl not found. Run backend.py with sensor connected to generate real BPM plots.")

    # ---------------------------------------------------------
    # 5. Librosa Audio Database Mapping (From real audio features)
    # ---------------------------------------------------------
    if os.path.exists('audio_db_log.json'):
        with open('audio_db_log.json', 'r') as f:
            audio_db = json.load(f)
            
        plt.figure(figsize=(9, 6))
        colors = {'layer1_ambient': '#2a9d8f', 'layer2_nature': '#e9c46a', 'layer3_melodic': '#e76f51'}
        labels = {'layer1_ambient': 'Layer 1: Ambient', 'layer2_nature': 'Layer 2: Nature', 'layer3_melodic': 'Layer 3: Melodic'}
        
        found_audio = False
        for cat, color in colors.items():
            if cat in audio_db:
                bpms = [item['features']['tempo'] for item in audio_db[cat]]
                cents = [item['features']['brightness'] for item in audio_db[cat]]
                if bpms:
                    found_audio = True
                    plt.scatter(bpms, cents, color=color, label=labels[cat], s=90, alpha=0.8, edgecolors='black')
        
        if found_audio:
            plt.title('Librosa Real Audio Database Categorization', fontsize=14, fontweight='bold')
            plt.xlabel('Tempo (BPM)', fontsize=12, fontweight='bold')
            plt.ylabel('Spectral Centroid (Brightness in Hz)', fontsize=12, fontweight='bold')
            plt.legend(fontsize=11)
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            plt.savefig('audio_database_real.png', dpi=300)
            plt.close()
            print("-> Created audio_database_real.png from real librosa logs!")
    else:
        print("-> audio_db_log.json not found. Run backend.py first to generate real audio features.")
        
if __name__ == "__main__":
    generate_plots()
