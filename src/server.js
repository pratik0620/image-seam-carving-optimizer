const { error } = require("console");
const app = require("./app");
const fs = require("fs/promises");
const path = require("path");

const PORT = 3000;
const uploadDir = path.join(__dirname, "..", "uploads");

async function startServer() {
  await fs.mkdir(uploadDir, { recursive: true });
  app.listen(PORT, () => {
    console.log(`Server running at http://localhost:${PORT}`);
  });
}

startServer().catch((error) => {
  console.error("Failed to start server:", error.message);
  process.exit(1);
});
