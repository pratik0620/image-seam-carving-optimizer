/**
 * Resize Routes
 *
 * Exposes POST /api/resize for content-aware image resizing.
 */

const express = require("express");
const { resizeImage } = require("../controllers/resizeController");

const router = express.Router();

router.post("/resize", resizeImage);

module.exports = router;
