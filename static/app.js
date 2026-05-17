const socket = io();

// DOM Elements
const bpmValue = document.getElementById('current-bpm');
const espStatus = document.getElementById('esp-status');
const sensorStatus = document.getElementById('sensor-status');
const wifiCount = document.getElementById('wifi-count');
const avgRssi = document.getElementById('avg-rssi');
const btCount = document.getElementById('bt-count');
const targetBpmSelect = document.getElementById('bpm-preset');
const startAudioBtn = document.getElementById('start-audio-btn');
const algoFeedback = document.getElementById('algo-feedback');

// State
let currentBpm = 72;
let targetBpm = 72;
let audioContext = null;
let audioDatabase = null;
let layers = {
    'layer1_ambient': { gainNode: null, source: null, currentTrack: null, volume: 1.0 },
    'layer2_nature': { gainNode: null, source: null, currentTrack: null, volume: 0.6 },
    'layer3_melodic': { gainNode: null, source: null, currentTrack: null, volume: 0.4 }
};

// --- Chart Setup ---
const ctx = document.getElementById('bpmChart').getContext('2d');
const chartData = {
    labels: Array(20).fill(''),
    datasets: [{
        label: 'Heart Rate',
        data: Array(20).fill(72),
        borderColor: '#66fcf1',
        backgroundColor: 'rgba(102, 252, 241, 0.1)',
        borderWidth: 2,
        fill: true,
        tension: 0.4,
        pointRadius: 0
    }]
};

const bpmChart = new Chart(ctx, {
    type: 'line',
    data: chartData,
    options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 0 },
        scales: {
            y: {
                min: 40,
                max: 120,
                grid: { color: 'rgba(255,255,255,0.05)' },
                ticks: { color: '#8b8c8d' }
            },
            x: {
                grid: { display: false },
                ticks: { display: false }
            }
        },
        plugins: {
            legend: { display: false }
        }
    }
});

// --- WebSocket Handling ---
socket.on('connection_status', (data) => {
    if (espStatus) {
        espStatus.innerText = data.status;
        espStatus.className = `status-indicator ${data.color}`;
    }
});

socket.on('sensor_data', (data) => {
    // Update BPM
    currentBpm = data.bpm > 0 ? data.bpm : currentBpm;
    bpmValue.innerText = currentBpm;
    
    // Update Signal Status
    if (data.quality === 1) {
        sensorStatus.innerText = "Signal: GOOD";
        sensorStatus.className = "status-indicator good";
    } else {
        sensorStatus.innerText = "Signal: NOISY/BAD";
        sensorStatus.className = "status-indicator";
    }

    // Update Environment
    wifiCount.innerText = data.wifi;
    avgRssi.innerText = data.rssi + " dBm";
    btCount.innerText = data.bt;

    // Update Chart
    chartData.datasets[0].data.push(currentBpm);
    chartData.datasets[0].data.shift();
    bpmChart.update();

    // Run Mixer Logic
    adjustMixer();
});

// --- Audio System ---
targetBpmSelect.addEventListener('change', (e) => {
    targetBpm = parseInt(e.target.value);
    adjustMixer();
});

startAudioBtn.addEventListener('click', async () => {
    if (audioContext) return;
    
    startAudioBtn.innerText = "Loading Sound Database...";
    startAudioBtn.disabled = true;

    try {
        const response = await fetch('/api/sounds');
        audioDatabase = await response.json();
        
        audioContext = new (window.AudioContext || window.webkitAudioContext)();
        
        startAudioBtn.innerText = "Audio Engine Active";
        startAudioBtn.style.background = "#00e676";
        startAudioBtn.style.color = "#000";

        // Initialize layers
        initLayer('layer1_ambient', 'l1');
        initLayer('layer2_nature', 'l2');
        initLayer('layer3_melodic', 'l3');

    } catch (err) {
        console.error(err);
        startAudioBtn.innerText = "Failed to load audio";
        startAudioBtn.style.background = "#ff4b4b";
    }
});

async function initLayer(layerKey, uiPrefix) {
    const layer = layers[layerKey];
    layer.gainNode = audioContext.createGain();
    layer.gainNode.connect(audioContext.destination);
    layer.gainNode.gain.value = layer.volume;

    playNextTrack(layerKey, uiPrefix);
}

async function playNextTrack(layerKey, uiPrefix) {
    const layer = layers[layerKey];
    const tracks = audioDatabase[layerKey];
    
    if (!tracks || tracks.length === 0) {
        document.getElementById(`${uiPrefix}-track`).innerText = "No files found";
        return;
    }

    // Pick a random track
    const track = tracks[Math.floor(Math.random() * tracks.length)];
    layer.currentTrack = track;

    // Update UI
    document.getElementById(`${uiPrefix}-track`).innerText = track.filename;
    
    // Update Tags based on deep analysis
    const tagsContainer = document.getElementById(`${uiPrefix}-tags`);
    tagsContainer.innerHTML = '';
    track.features.tags.forEach(tag => {
        const span = document.createElement('span');
        span.className = 'tag';
        span.innerText = tag;
        tagsContainer.appendChild(span);
    });

    try {
        const response = await fetch(track.path);
        const arrayBuffer = await response.arrayBuffer();
        const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);

        const source = audioContext.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(layer.gainNode);
        
        // Loop or play next when ended
        source.onended = () => playNextTrack(layerKey, uiPrefix);
        
        source.start();
        layer.source = source;
    } catch (err) {
        console.error(`Error playing ${track.filename}:`, err);
        setTimeout(() => playNextTrack(layerKey, uiPrefix), 5000);
    }
}

function adjustMixer() {
    if (!audioContext) return;

    // Destresser Algorithm Logic
    // Difference between current and target state
    const diff = currentBpm - targetBpm;
    let feedback = `Target: ${targetBpm} BPM. Current: ${currentBpm} BPM. `;

    // If heart rate is much higher than target, we want MORE ambient, LESS melodic
    if (diff > 10) {
        layers['layer1_ambient'].gainNode.gain.setTargetAtTime(1.0, audioContext.currentTime, 2.0);
        layers['layer2_nature'].gainNode.gain.setTargetAtTime(0.8, audioContext.currentTime, 2.0);
        layers['layer3_melodic'].gainNode.gain.setTargetAtTime(0.1, audioContext.currentTime, 2.0);
        feedback += "High stress detected. Maximizing ambient and nature layers, suppressing melodic stimuli.";
        updateVisualizer(1.0, 0.8, 0.1);
    } 
    // If heart rate is slightly higher
    else if (diff > 0) {
        layers['layer1_ambient'].gainNode.gain.setTargetAtTime(0.8, audioContext.currentTime, 2.0);
        layers['layer2_nature'].gainNode.gain.setTargetAtTime(0.6, audioContext.currentTime, 2.0);
        layers['layer3_melodic'].gainNode.gain.setTargetAtTime(0.3, audioContext.currentTime, 2.0);
        feedback += "Slightly elevated BPM. Balancing ambient with gentle melodic components.";
        updateVisualizer(0.8, 0.6, 0.3);
    } 
    // If heart rate is at or below target
    else {
        layers['layer1_ambient'].gainNode.gain.setTargetAtTime(0.6, audioContext.currentTime, 2.0);
        layers['layer2_nature'].gainNode.gain.setTargetAtTime(0.5, audioContext.currentTime, 2.0);
        layers['layer3_melodic'].gainNode.gain.setTargetAtTime(0.6, audioContext.currentTime, 2.0);
        feedback += "Target state achieved. Harmonizing all layers to maintain equilibrium.";
        updateVisualizer(0.6, 0.5, 0.6);
    }

    algoFeedback.innerText = feedback;
}

function updateVisualizer(v1, v2, v3) {
    document.querySelector('#layer1-container .bar').style.width = `${v1 * 100}%`;
    document.querySelector('#layer2-container .bar').style.width = `${v2 * 100}%`;
    document.querySelector('#layer3-container .bar').style.width = `${v3 * 100}%`;
}
