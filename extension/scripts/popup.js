let countBtn = document.querySelector("#addBtn");
let countEl = document.querySelector("#countEl");
let count = 0;

countBtn.addEventListener("click", ()=>{
    count++;
    countEl.textContent = count;
    console.log("Button clicked", count);
})