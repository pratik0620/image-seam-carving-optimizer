const express = require("express");
const upload = require("../middleware/uploadMiddleware");
const { uploadImage } = require("../controllers/uploadController");

const router = express.Router();

router.get("/health", (req, res) => {
  res.json({
    status: "success",
    message: "Image Seam Carving API is running.",
  });
});

router.post("/upload", upload.single("image"), uploadImage);

module.exports = router;
