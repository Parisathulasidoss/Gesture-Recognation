const video = document.getElementById('video');
const gestureDisplay = document.getElementById('gesture-display');
const socket = io();

socket.on('connect', () => {
    console.log('Connected to server');
});

socket.on('frame', (data) => {
    video.src = `data:image/jpeg;base64,${data.image}`;
});

socket.on('gesture', (data) => {
    gestureDisplay.innerText = data.action || 'No gesture detected';
});

navigator.mediaDevices.getUserMedia({ video: true })
    .then(stream => {
        video.srcObject = stream;
    })
    .catch(err => {
        console.error("error accessing camera", err);
    });
