const express = require("express");
const uploadRoutes = require("./routes/uploadRoutes");
const errorHandler = require("./utils/errorHandler");

const app = express();

app.use(express.json());

app.use("/api", uploadRoutes);

app.use(errorHandler);

module.exports = app;
