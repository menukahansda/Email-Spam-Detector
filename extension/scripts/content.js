const observer = new MutationObserver(()=>{
  const emailData = {
    subject: document.querySelector("h2.hP")?.innerText || "",            
    body: document.querySelector("div.a3s")?.innerText || "",               
    sender: document.querySelector(".gD")?.getAttribute("email") || ""     
};
  if(emailData.subject || emailData.body || emailData.sender){
    console.log("Extracted email data:", emailData);
    const browser = window.browser || window.chrome;
    browser.runtime.sendMessage({ emailData }, (response) => {
    if (chrome.runtime.lastError) {
        console.error(chrome.runtime.lastError);
        return;
    }
    if (response && response.success) {
        alert(`AI Prediction: ${response.result}`);
    }
});
    observer.disconnect(); 
  }
});

observer.observe(document.body, { childList: true, subtree: true });
console.log("Content script running and observing for email data...");