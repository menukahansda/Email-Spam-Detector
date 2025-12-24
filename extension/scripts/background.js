const api = (typeof browser !== "undefined") ? browser : chrome;

console.log("Extension running from background script");

api.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.emailData) {
    console.log("Processing email data:", message.emailData);

    fetch("http://localhost:3000/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        subject: message.emailData.subject,
        sender: message.emailData.sender,
        content: message.emailData.body
      }),
    })
      .then((response) => response.json())
      .then((data) => {
        console.log("AI Result:", data.prediction);
        sendResponse({
          success: true,
          result: data.prediction 
        });
      })
      .catch((error) => {
        console.error("Fetch error:", error);
        sendResponse({
          success: false,
          error: "Could not reach the AI server."
        });
      });

    return true; 
  }
});