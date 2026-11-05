const app = require("./app");
const fs = require("fs/promises");
const path = require("path");

const PORT = process.env.PORT || 3000;
const uploadDir = path.join(__dirname, "..", "uploads");
const outputDir = path.join(__dirname, "..", "outputs");

async function startServer() {
  await fs.mkdir(uploadDir, { recursive: true });
  await fs.mkdir(outputDir, { recursive: true });
  app.listen(PORT, () => {
    console.log(`Server running at http://localhost:${PORT}`);
  });
}

startServer().catch((error) => {
  console.error("Failed to start server:", error.message);
  process.exit(1);
});
