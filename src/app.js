const express = require("express");
const path = require("path");
const uploadRoutes = require("./routes/uploadRoutes");
const resizeRoutes = require("./routes/resizeRoutes");
const errorHandler = require("./utils/errorHandler");

const app = express();

app.use(express.json());

// Serve static frontend assets from root 'frontend/' directory
app.use(express.static(path.join(__dirname, "..", "frontend")));

// Image cache control headers to prevent caching of dynamic/overwritten images
const staticImageOptions = {
  setHeaders: (res) => {
    res.set("Cache-Control", "no-cache, no-store, must-revalidate");
    res.set("Pragma", "no-cache");
    res.set("Expires", "0");
  },
};

// Expose uploads and outputs directories
app.use("/uploads", express.static(path.join(__dirname, "..", "uploads"), staticImageOptions));
app.use("/outputs", express.static(path.join(__dirname, "..", "outputs"), staticImageOptions));

// Mount API routes
app.use("/api", uploadRoutes);
app.use("/api", resizeRoutes);

// Global error handler
app.use(errorHandler);

module.exports = app;
