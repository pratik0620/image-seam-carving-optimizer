const multer = require("multer");

function errorHandler(err, req, res, next) {
  if (res.headersSent) {
    return next(err);
  }

  const status = err.status || (err instanceof multer.MulterError ? 400 : 500);

  let message = "An internal server error occurred.";

  if (err instanceof multer.MulterError) {
    if (err.code === "LIMIT_FILE_SIZE") {
      message = "Image must be 10 MB or smaller.";
    } else if (err.code === "LIMIT_FILE_COUNT") {
      message = "Only one image can be uploaded at a time.";
    } else {
      message = err.message;
    }
  } else if (status !== 500) {
    message = err.message;
  }

  res.status(status).json({
    status: "error",
    message,
  });
}

module.exports = errorHandler;
