const socket = io();

// DOM Elements
const video = document.getElementById('videoElement');
const canvas = document.getElementById('canvasElement');
const ctx = canvas.getContext('2d');
const videoOverlay = document.getElementById('videoOverlay');

const predictionValue = document.getElementById('predictionValue');
const holdProgressBar = document.getElementById('holdProgressBar');
const confText = document.getElementById('confText');
const displayText = document.getElementById('displayText');
const meaningBox = document.getElementById('meaningBox');
const phraseInsightsBox = document.getElementById('phraseInsightsBox');
const readSentenceBtn = document.getElementById('readSentenceBtn');

const camToggle = document.getElementById('camToggle');
const audioToggle = document.getElementById('audioToggle');
const resetBtn = document.getElementById('resetBtn');
const effacerBtn = document.getElementById('effacerBtn');
const confSlider = document.getElementById('confSlider');
const confSliderValue = document.getElementById('confSliderValue');

// Navigation
const navItems = document.querySelectorAll('.nav-item');
const pages = document.querySelectorAll('.page');

// History Page Elements
const statTotal = document.getElementById('statTotal');
const statAccuracy = document.getElementById('statAccuracy');
const statUptime = document.getElementById('statUptime');
const historyList = document.getElementById('historyList');
const searchInput = document.getElementById('searchInput');
const clearHistoryBtn = document.getElementById('clearHistoryBtn');

let stream = null;
let processingInterval = null;
let isCameraActive = true;

// State
let currentText = "";
let sentence = "";
let CONFIDENCE_THRESHOLD = 0.70;

// Hold-to-confirm logic
let holdingLetter = "";
let holdStartTime = null;
let lastValidatedLetter = "";
const HOLD_DURATION = 1200; // 1.2 seconds

// History State
let historyData = []; // Array of objects
let sessionStartTime = Date.now();
let detectionCount = 0;
let totalConfidence = 0;

// Definitions logic
async function getWordMeaning(word) {
    if (!word) return;
    const upperWord = word.toUpperCase();
    meaningBox.innerHTML = `<span class="loading-animation">🔍 ANALYZING NEURAL SEMANTICS: ${upperWord}...</span>`;
    
    try {
        const response = await fetch(`https://api.dictionaryapi.dev/api/v2/entries/en/${word.toLowerCase()}`);
        if (!response.ok) throw new Error("Word not found");
        
        const data = await response.json();
        const definition = data[0].meanings[0].definitions[0].definition;
        
        meaningBox.innerHTML = `<div class="meaning-result">
            <span class="meaning-word">${upperWord}</span>
            <p class="meaning-def">${definition}</p>
        </div>`;
    } catch (err) {
        meaningBox.innerHTML = `<div class="meaning-error">
            <span class="meaning-word">${upperWord}</span>
            <p class="meaning-def">No semantic definition found in the public neural database.</p>
        </div>`;
    }
}

function speak(text) {
    if (!audioToggle.checked || !text.trim()) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = 'en-US';
    window.speechSynthesis.speak(utterance);
}

// Navigation Logic
navItems.forEach(item => {
    item.addEventListener('click', () => {
        navItems.forEach(nav => nav.classList.remove('active'));
        item.classList.add('active');
        
        const target = item.getAttribute('data-target');
        pages.forEach(page => {
            page.classList.remove('active');
            if (page.id === target) page.classList.add('active');
        });
    });
});

// UI Updates
function updateDisplay() {
    displayText.innerHTML = `<span style="color:var(--text-muted)">SENTENCE:</span> <b>${sentence}</b> <span style="color:var(--text-muted); margin-left:10px;">WORD:</span> ${currentText}`;
    if (sentence.trim()) {
        console.log("Emitting phrase for analysis:", sentence);
        socket.emit('analyze_phrase', { phrase: sentence });
    }
}

// History Logic
function addHistoryEntry(word, confidence, duration) {
    detectionCount++;
    totalConfidence += confidence;
    
    const entry = {
        word: word,
        confidence: confidence,
        duration: duration,
        timestamp: new Date()
    };
    
    historyData.push(entry);
    updateHistoryStats();
    renderHistory();
}

function updateHistoryStats() {
    statTotal.textContent = detectionCount.toLocaleString();
    if (detectionCount > 0) {
        statAccuracy.textContent = (totalConfidence / detectionCount * 100).toFixed(1) + "%";
    } else {
        statAccuracy.textContent = "0.0%";
    }
}

function renderHistory() {
    const filterText = searchInput.value.toLowerCase();
    historyList.innerHTML = "";
    
    // Reverse for newest first
    const filtered = historyData.filter(item => item.word.toLowerCase().includes(filterText)).reverse();
    
    filtered.forEach(item => {
        const isLowConf = item.confidence < 0.90;
        const badge = isLowConf ? "LOW_CONF" : "VERIFIED";
        const confClass = isLowConf ? "low-conf" : "";
        const timeStr = item.timestamp.toISOString().replace('T', ' | ').substring(0, 21) + ' UTC';
        
        const html = `
            <div class="history-item ${confClass}">
                <div class="history-dot"></div>
                <div class="history-main">
                    <h4>${item.word} <span class="history-badge">${badge}</span></h4>
                    <span class="history-time">${timeStr}</span>
                </div>
                <div class="history-metrics">
                    <div class="metric">
                        <span class="metric-label">CONFIDENCE</span>
                        <span class="metric-value">${(item.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div class="metric">
                        <span class="metric-label">DURATION</span>
                        <span class="metric-value">${item.duration}s</span>
                    </div>
                </div>
            </div>
        `;
        historyList.insertAdjacentHTML('beforeend', html);
    });
}

searchInput.addEventListener('input', renderHistory);
clearHistoryBtn.addEventListener('click', () => {
    historyData = [];
    detectionCount = 0;
    totalConfidence = 0;
    updateHistoryStats();
    renderHistory();
});

// Uptime Tracker
setInterval(() => {
    const diff = Math.floor((Date.now() - sessionStartTime) / 60000); // minutes
    const hours = Math.floor(diff / 60);
    const mins = diff % 60;
    statUptime.textContent = `${hours}H ${mins}M`;
}, 60000);


let isProcessing = false;
async function startCamera() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({ video: true });
        video.srcObject = stream;
        video.style.display = 'block';
        videoOverlay.style.display = 'none';
        // Faster interval (100ms) for better responsiveness
        processingInterval = setInterval(sendFrame, 100);
    } catch (err) {
        console.error("Error: ", err);
    }
}

function stopCamera() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }
    if (processingInterval) {
        clearInterval(processingInterval);
        processingInterval = null;
    }
    isProcessing = false;
    video.style.display = 'none';
    videoOverlay.style.display = 'flex';
}

function sendFrame() {
    if (isProcessing) return; // Wait for previous response (Ping-Pong pattern)
    if (!stream || video.readyState !== 4) return;
    
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    
    const dataURL = canvas.toDataURL('image/jpeg', 0.5); // Slightly lower quality for speed
    isProcessing = true;
    socket.emit('process_frame', dataURL);
}

// Listeners
camToggle.addEventListener('change', (e) => {
    isCameraActive = e.target.checked;
    if (isCameraActive) startCamera();
    else stopCamera();
});

resetBtn.addEventListener('click', () => {
    currentText = "";
    sentence = "";
    lastValidatedLetter = "";
    holdingLetter = "";
    holdStartTime = null;
    holdProgressBar.style.width = "0%";
    predictionValue.textContent = "...";
    confText.textContent = "0.0%";
    meaningBox.innerHTML = "Awaiting complete word...";
    phraseInsightsBox.innerHTML = "";
    updateDisplay();
});

effacerBtn.addEventListener('click', () => {
    if (currentText.length > 0) {
        currentText = currentText.slice(0, -1);
        updateDisplay();
    }
});

readSentenceBtn.addEventListener('click', () => {
    if (sentence.trim()) speak(sentence);
    else if (currentText.trim()) speak(currentText);
});

confSlider.addEventListener('input', (e) => {
    CONFIDENCE_THRESHOLD = e.target.value / 100;
    confSliderValue.textContent = `${e.target.value}%`;
});

// Toggle Neural Settings Logic
const toggleNeuralSettings = document.getElementById('toggleNeuralSettings');
const neuralSettingsArea = document.getElementById('neuralSettingsArea');

if (toggleNeuralSettings && neuralSettingsArea) {
    toggleNeuralSettings.addEventListener('click', () => {
        const isHidden = neuralSettingsArea.style.display === 'none';
        neuralSettingsArea.style.display = isHidden ? 'block' : 'none';
        toggleNeuralSettings.textContent = isHidden ? '✖ CLOSE NEURAL CORE' : '⚙️ CONFIGURE NEURAL CORE';
        toggleNeuralSettings.classList.toggle('outline', !isHidden);
    });
}

// Socket Logic
socket.on('prediction_result', (data) => {
    isProcessing = false; // Release lock for next frame
    const { letter, prob } = data;
    
    if (letter !== 'Error') {
        predictionValue.textContent = letter;
        confText.textContent = `${(prob * 100).toFixed(1)}%`;

        if (prob > CONFIDENCE_THRESHOLD) {
            if (letter !== 'nothing' && letter !== '...') {
                if (letter !== holdingLetter) {
                    holdingLetter = letter;
                    holdStartTime = Date.now();
                    holdProgressBar.style.width = "0%";
                } else {
                    if (letter === lastValidatedLetter) {
                        holdProgressBar.style.width = "100%";
                    } else {
                        const elapsed = Date.now() - holdStartTime;
                        const progress = Math.min((elapsed / HOLD_DURATION) * 100, 100);
                        holdProgressBar.style.width = `${progress}%`;
                        
                        if (elapsed >= HOLD_DURATION) {
                            let wordToLog = letter;
                            
                            if (letter === 'space') {
                                if (currentText) {
                                    const word = currentText.toUpperCase();
                                    getWordMeaning(word);
                                    
                                    sentence += word + " ";
                                    wordToLog = word;
                                    speak(word);
                                    currentText = "";
                                }
                            } else if (letter === 'del') {
                                if (currentText.length > 0) currentText = currentText.slice(0, -1);
                                wordToLog = "DELETE";
                            } else {
                                currentText += letter;
                            }
                            
                            addHistoryEntry(wordToLog, prob, (HOLD_DURATION/1000).toFixed(2));
                            lastValidatedLetter = letter;
                            updateDisplay();
                        }
                    }
                }
            }
        } else {
            holdingLetter = "";
            holdStartTime = null;
            holdProgressBar.style.width = "0%";
        }
        
        if (letter === 'nothing' || prob < 0.3) {
            lastValidatedLetter = "";
            holdingLetter = "";
            holdStartTime = null;
            holdProgressBar.style.width = "0%";
        }
    }
});

socket.on('phrase_analysis_result', (data) => {
    console.log("Received phrase analysis:", data);
    const { sentiment, intent, subjectivity, summary } = data;
    
    const sentimentClass = sentiment.toLowerCase();
    
    phraseInsightsBox.innerHTML = `
        <div class="insight-summary" style="margin-bottom:10px; color:var(--primary); font-weight:bold;">
            ${summary}
        </div>
        <div class="insight-item">
            <span class="insight-label">Intent</span>
            <span class="insight-value">${intent}</span>
        </div>
        <div class="insight-item">
            <span class="insight-label">Sentiment</span>
            <span class="insight-value ${sentimentClass}">${sentiment}</span>
        </div>
        <div class="insight-item">
            <span class="insight-label">Context</span>
            <span class="insight-value">${subjectivity}</span>
        </div>
    `;
});

startCamera();
updateDisplay();
updateHistoryStats();
