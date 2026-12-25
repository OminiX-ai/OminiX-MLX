/* Additions to the MLX C API used by OminiX-MLX: backend selection for distributed groups. */

#include <string>

#include "mlx/c/distributed_group.h"
#include "mlx/c/error.h"
#include "mlx/c/private/mlx.h"

extern "C" mlx_distributed_group mlx_distributed_init_backend(
    bool strict,
    const char* backend) {
  try {
    return mlx_distributed_group_new_(
        mlx::core::distributed::init(strict, std::string(backend)));
  } catch (std::exception& e) {
    mlx_error(e.what());
    return mlx_distributed_group_new_();
  }
}

extern "C" int mlx_distributed_group_free(mlx_distributed_group group) {
  try {
    mlx_distributed_group_free_(group);
  } catch (std::exception& e) {
    mlx_error(e.what());
    return 1;
  }
  return 0;
}
