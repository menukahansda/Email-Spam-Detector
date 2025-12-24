import express from "express"
import cors from "cors"
import dotenv  from "dotenv";

dotenv.config()
const port = process.env.PORT || 3000;
const App = express()
App.use(cors())
App.use(express.json());

App.post("/predict", async (req, res) => {
    const { subject, sender, content } = req.body;
    console.log("Processing:", subject);

    const fullText = `Subject: ${subject}\nSender: ${sender}\nContent: ${content}`;

    try {
        const response = await fetch('http://127.0.0.1:5000/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email: fullText })
        });

        const data = await response.json();
        res.json({ prediction: data.prediction });
    } catch (error) {
        console.error("Connection to Python failed:", error);
        res.status(500).json({ error: "AI Server down" });
    }
});

App.listen(port, ()=>{
    console.log(`Server running on port ${port}`);
})